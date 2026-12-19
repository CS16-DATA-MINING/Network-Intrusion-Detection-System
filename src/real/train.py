"""Entraîne et évalue les modèles « trafic réel » (python -m src.real.train).

Écrit models/real/*.joblib + registry.json et reports/metrics/real_traffic.json. Ne touche pas aux modèles UNSW-NB15.
"""
from __future__ import annotations

import json
import os
from datetime import date

import joblib
import numpy as np
import pandas as pd
from sklearn.tree import export_text

from src import config as C
from src.integrity import file_hash
from src.real import models as M
from src.real.build import OUT_DIR, external_pcap
from src.real.corpus import CACHE_DIR
from src.real.sessions import FEATURE_GROUPS, FEATURES, RANK_MAX

REPORT = C.METRICS_DIR / "real_traffic.json"
WORK = CACHE_DIR.parent / "_train"
JOBS = int(os.environ.get("NIDS_JOBS", "3"))


def data() -> dict[str, pd.DataFrame]:
    return {k: pd.read_csv(OUT_DIR / f"{k}.csv", low_memory=False) for k in ("train", "test", "external")}


def views(d: dict) -> dict[str, pd.DataFrame]:
    """Jeux d'évaluation : exercices récents, exercices externes, puis les autres sources."""
    t = d["test"]
    return {"exercises_2025_2026": t[t["source"] == "exercises"], "external_2024": d["external"],
            "infections_2024_2026": t[t["source"] == "infections"], "other_sources": t[~t["source"].isin(["exercises", "infections"])]}


def unsw_baseline(ext: pd.DataFrame) -> dict:
    """Modèles UNSW-NB15 déployés sur les mêmes conversations : alerte si au moins un de leurs flux est signalé."""
    from src.models import load_registry, predict_proba_frame
    from src.pcap import pcap_to_flows
    from src.preprocessing import clean_dataframe
    out, reg = {}, load_registry()
    flows = {c: clean_dataframe(pcap_to_flows(external_pcap(c))) for c in ext["capture"].unique()}
    for prof in ("full", "portable"):
        key, hit = reg["best"][prof]["binary"], np.zeros(len(ext))
        for c, f in flows.items():
            a = f[predict_proba_frame(f, "binary", key, prof)[0][:, 1] >= 0.5]
            for i, r in enumerate(ext.itertuples()):
                if r.capture == c:
                    ends = (a["srcip"].eq(r.srcip) & a["dstip"].eq(r.dstip) & a["dsport"].eq(r.dsport)) | (
                        a["dstip"].eq(r.srcip) & a["srcip"].eq(r.dstip) & a["sport"].eq(r.dsport))
                    hit[i] = (ends & a["stime"].between(int(r.start), r.end)).any()
        out[prof] = {"name": reg["models"][prof]["binary"][key]["name"], **M.evaluate(ext, hit, 0.5)}
    return out


def importance(model, df: pd.DataFrame, base: float, rng, repeats: int = 5) -> list[dict]:
    """Perte de précision moyenne quand une variable est mélangée (sur les données hors apprentissage fournies)."""
    X, out = df[FEATURES].to_numpy(float), []
    for j, f in enumerate(FEATURES):
        s = []
        for _ in range(repeats):
            Z = X.copy()
            Z[:, j] = rng.permutation(Z[:, j])
            s.append(M.score(df, model.predict_proba(Z)[:, 1]))
        out.append({"feature": f, "drop": float(base - np.mean(s))})
    return sorted(out, key=lambda r: -r["drop"])


def main() -> None:
    d = data()
    tr, ev = d["train"], views(d)
    tr = tr[tr["source"].isin(M.TRAIN_SOURCES)].reset_index(drop=True)
    cv = M.folds(tr)
    M.DIR.mkdir(parents=True, exist_ok=True)
    reg = {"created": str(date.today()), "schema": M.schema(), "features": FEATURES, "models": {}}
    rep: dict = {"created": reg["created"], "data": json.loads((OUT_DIR / "metadata.json").read_text(encoding="utf-8")),
                 "used": {"rows": len(tr), "malicious": int(tr["label"].sum()), "captures": int(tr["capture"].nunique()), "sources": list(M.TRAIN_SOURCES)},
                 "protocol": {"folds": M.FOLDS, "max_fpr_strict": M.MAX_FPR}, "models": {}}
    WORK.mkdir(parents=True, exist_ok=True)
    stamp = file_hash(OUT_DIR / "train.csv")[:10]
    for s in M.specs():
        memo = WORK / f"{s.key}_{stamp}.joblib"            # reprise après interruption
        pipe, params, p, trace = joblib.load(memo) if memo.exists() else M.tune(s, tr, cv, JOBS)
        joblib.dump((pipe, params, p, trace), memo)
        th = M.thresholds(tr, p)
        model = M.fit(pipe, tr, s.weighted, max_other=s.max_other)
        joblib.dump(model, M.DIR / f"{s.key}.joblib", compress=3)
        e = tr["source"].eq("exercises").to_numpy()
        r = {"name": s.name, "params": {k: v.item() if hasattr(v, "item") else v for k, v in params.items()},
             "cv_ap": M.score(tr, p), "n_candidates": len(trace), "thresholds": th,
             "cv": {m: M.evaluate(tr[e], p[e], x) for m, x in th.items()}, "eval": {}}
        for v, df in ev.items():
            q = model.predict_proba(df[FEATURES].to_numpy(float))[:, 1]
            r["eval"][v] = {m: M.evaluate(df, q, x) for m, x in th.items()}
        rep["models"][s.key] = r
        reg["models"][s.key] = {"name": s.name, "file": f"{s.key}.joblib", "params": r["params"], "thresholds": th, "cv_ap": r["cv_ap"]}
        print(f"{s.name:48s} AP CV {r['cv_ap']:.3f} | " + " | ".join(
            f"{v} F1 {x['balanced']['f1']:.2f} R {x['balanced']['recall']:.2f} FPR {x['balanced']['fpr']:.3f}" for v, x in r["eval"].items())
            , flush=True)
    best = max(reg["models"], key=lambda k: reg["models"][k]["cv_ap"])
    reg["best"] = rep["best"] = best
    # référence sans apprentissage : « domaine absent de la liste des domaines populaires »
    rule = lambda x: (x["dom_rank"] >= np.log10(RANK_MAX)).to_numpy(float)  # noqa: E731
    rep["rule"] = {v: M.evaluate(df, rule(df), 0.5) for v, df in ev.items()}
    e = tr[tr["source"].eq("exercises")]
    rep["rule"]["cv"] = M.evaluate(e, rule(e), 0.5)
    rep["unsw_baseline"] = unsw_baseline(ev["external_2024"])
    sp = next(s for s in M.specs() if s.key == best)
    pipe = sp.pipe.set_params(**{k: v for k, v in rep["models"][best]["params"].items()})
    rep["ablation"] = [{"removed": g, "cv_ap": M.score(tr, M.oof(pipe, tr, sp.weighted, cv, [f for f in FEATURES if f not in fs], sp.max_other))}
                       for g, fs in FEATURE_GROUPS.items()]
    f0, f1 = cv[0]                                        # importance mesurée hors apprentissage, jamais sur le test
    m0 = M.fit(pipe, tr.iloc[f0], sp.weighted, max_other=sp.max_other)
    va = tr.iloc[f1]
    rep["importance"] = importance(m0, va, M.score(va, m0.predict_proba(va[FEATURES].to_numpy(float))[:, 1]), np.random.default_rng(M.RS))
    rep["small_tree"] = export_text(M.joblib.load(M.DIR / "cart_small.joblib")[-1], feature_names=FEATURES, decimals=2)
    M.REGISTRY.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    REPORT.write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    print("retenu (validation croisée) :", best)
    print("ablation", [(a["removed"], round(a["cv_ap"], 3)) for a in rep["ablation"]])
    print("importance", [(r["feature"], round(r["drop"], 3)) for r in rep["importance"][:12]])


if __name__ == "__main__":
    main()
