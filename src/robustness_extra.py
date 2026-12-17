"""Audits complémentaires appelés par ``python -m src.run_robustness`` (sections 9 à 14).

 9. Seuil choisi en validation croisée (« out-of-fold ») : le test ne sert qu'à vérifier le résultat.
10. Calibration de chaque modèle binaire (Brier, ECE), et effet d'un recalage isotonique / sigmoïde du
    modèle déployé, ajusté uniquement sur les probabilités out-of-fold de l'entraînement.
11. Quasi-doublons entre entraînement et test (features arrondies à 3, 2 puis 1 chiffres significatifs).
12. Performance par sous-groupe (protocole, service, état, taille du flux, TTL source).
13. Détecteur à base de règles Apriori, comparé aux modèles.
14. Classifieur hiérarchique (attaque ? puis famille) et option de rejet (« je ne sais pas »).

Ces audits ne changent ni les modèles déployés ni le seuil par défaut (0,5).
"""
from __future__ import annotations

from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

from src import config as C
from src.preprocessing import feature_frame

RS = C.RANDOM_STATE
MIN_GROUP = 50            # en dessous, un taux par sous-groupe n'est pas interprétable


def _bin(y, pred) -> dict:
    y, pred = np.asarray(y), np.asarray(pred).astype(int)
    neg, pos = int((y == 0).sum()), int((y == 1).sum())
    return {"precision": float(precision_score(y, pred, zero_division=0)) if pred.any() else None,
            "recall": float(recall_score(y, pred, zero_division=0)) if pos else None,
            "f1": float(f1_score(y, pred, zero_division=0)) if pos else None,
            "fpr": float(((pred == 1) & (y == 0)).sum() / neg) if neg else None}


# --------------------------------------------------------------------------- 9 et 10
def oof_probabilities(train: pd.DataFrame, reg: dict, n_max: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """P(attaque) de chaque flux d'entraînement, prédite par un modèle qui ne l'a jamais vu (5 plis)."""
    from src.models import model_specs
    key = reg["best"]["full"]["binary"]
    spec = next((s for s in model_specs() if s.key == key), None)
    n = spec.fit_subsample if spec is not None and spec.fit_subsample else len(train)
    n = min(n, n_max or n, len(train))        # même volume que l'ajustement final (SVM : 25 000 flux)
    df = train if n == len(train) else train_test_split(
        train, train_size=n, stratify=train[C.TARGET_BINARY], random_state=RS)[0]
    y = df[C.TARGET_BINARY].to_numpy()
    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=RS)
    pipe = clone(joblib.load(C.BINARY_MODEL_DIR / "pipeline.joblib"))
    return cross_val_predict(pipe, feature_frame(df), y, cv=cv, method="predict_proba")[:, 1], y


def choose_threshold(y: np.ndarray, proba: np.ndarray, max_fpr: float | None = None) -> float:
    """Seuil de F1 maximal, ou (``max_fpr``) le plus petit seuil respectant ce taux de fausses alertes."""
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    if max_fpr is not None:
        neg = proba[y == 0]
        ok = [t for t in grid if (neg >= t).mean() <= max_fpr]
        return float(ok[0]) if ok else float(grid[-1])
    f1 = np.array([f1_score(y, proba >= t, zero_division=0) for t in grid])
    best = grid[f1 >= f1.max() - 1e-12]
    return float(best[np.abs(best - 0.5).argmin()])          # à égalité : le plus proche de 0,5


def oof_threshold(train: pd.DataFrame, test: pd.DataFrame, reg: dict, n_max: int | None = None) -> dict:
    """Sortie : threshold_oof.csv, et oof_binary.npz (réutilisé par l'audit de calibration)."""
    proba, y = oof_probabilities(train, reg, n_max)
    np.savez_compressed(C.METRICS_DIR / "oof_binary.npz", proba=proba.astype("float32"), y=y.astype("int8"))
    pipe = joblib.load(C.BINARY_MODEL_DIR / "pipeline.joblib")
    pt, yt = pipe.predict_proba(feature_frame(test))[:, 1], test[C.TARGET_BINARY].to_numpy()
    rows = []
    for rule, t in (("défaut", 0.5), ("F1 maximal", choose_threshold(y, proba)),
                    ("fausses alertes ≤ 1 %", choose_threshold(y, proba, 0.01)),
                    ("fausses alertes ≤ 0,5 %", choose_threshold(y, proba, 0.005))):
        rows.append({"rule": rule, "threshold": t, **{f"cv_{k}": v for k, v in _bin(y, proba >= t).items()},
                     **{f"test_{k}": v for k, v in _bin(yt, pt >= t).items()}})
        print(f"  {rule:<24} seuil {t:.2f} : F1 CV={rows[-1]['cv_f1']:.4f} test={rows[-1]['test_f1']:.4f} "
              f"FPR test={rows[-1]['test_fpr']:.4f}")
    pd.DataFrame(rows).to_csv(C.METRICS_DIR / "threshold_oof.csv", index=False)
    return {"model": reg["best"]["full"]["binary"], "rows": rows, "n_oof": int(len(y)),
            "recommended": rows[1]["threshold"], "deployed_threshold": 0.5}


def calibration_models(test: pd.DataFrame, reg: dict) -> dict:
    """Sortie : calibration_models.csv. Brier et ECE de chaque modèle binaire, des deux profils."""
    from src.run_robustness import calibration_table
    X, y = feature_frame(test), test[C.TARGET_BINARY].to_numpy()
    rows = []
    for profile, tasks in reg["models"].items():
        for key, m in tasks["binary"].items():
            path = C.ALL_MODELS_DIR / m["file"]
            if key == "zero_r" or not path.exists():
                continue
            p = joblib.load(path).predict_proba(X)[:, 1]
            rows.append({"profile": profile, "key": key, "name": m["name"], "brier": float(brier_score_loss(y, p)),
                         "ece": calibration_table(y, p)[1], "deployed": key == reg["best"][profile]["binary"]})
    rows.sort(key=lambda r: (r["profile"], r["brier"]))
    pd.DataFrame(rows).to_csv(C.METRICS_DIR / "calibration_models.csv", index=False)
    out = {"rows": rows}
    oof = C.METRICS_DIR / "oof_binary.npz"
    if oof.exists():
        d = np.load(oof)
        po, yo = d["proba"].astype(float), d["y"].astype(int)
        pt = joblib.load(C.BINARY_MODEL_DIR / "pipeline.joblib").predict_proba(X)[:, 1]
        logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / np.clip(1 - p, 1e-6, 1)).reshape(-1, 1)  # noqa: E731
        iso = IsotonicRegression(out_of_bounds="clip").fit(po, yo).predict(pt)
        sig = LogisticRegression(C=1e6).fit(logit(po), yo).predict_proba(logit(pt))[:, 1]
        out["recalibration"] = [{"method": n, "brier": float(brier_score_loss(y, p)), "ece": calibration_table(y, p)[1]}
                                for n, p in (("aucune (déployé)", pt), ("isotonique", iso), ("sigmoïde (Platt)", sig))]
        print("  recalage :", {r["method"]: round(r["brier"], 5) for r in out["recalibration"]})
    return out


# --------------------------------------------------------------------------- 11
def round_significant(x: np.ndarray, digits: int) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = np.where(x == 0, 1.0, 10.0 ** (digits - 1 - np.floor(np.log10(np.abs(x)))))
    return np.round(x * mag) / mag


def coarse_hash(df: pd.DataFrame, digits: int | None) -> np.ndarray:
    """Empreinte des 39 features ; ``digits`` chiffres significatifs (None = valeurs exactes)."""
    f = feature_frame(df).copy()
    if digits is not None:
        f[C.NUMERIC_FEATURES] = round_significant(f[C.NUMERIC_FEATURES].to_numpy(dtype=float), digits)
    return pd.util.hash_pandas_object(f, index=False).to_numpy()


def near_duplicates(train: pd.DataFrame, test: pd.DataFrame, reg: dict) -> dict:
    """Sorties : near_duplicates.csv, repeated_vectors.csv.

    Le nettoyage supprime les doublons (features + étiquette) AVANT le découpage : un vecteur du test déjà présent
    dans l'entraînement y porte donc forcément une AUTRE étiquette. Un modèle qui mémorise se trompe alors toujours,
    et un méta-modèle peut apprendre à exploiter ce biais. ``models`` compare donc les modèles multi-classes
    séparément sur les vecteurs déjà vus et jamais vus."""
    yb = test[C.TARGET_BINARY].to_numpy()
    ym = test[C.TARGET_MULTI].map({c: i for i, c in enumerate(C.ATTACK_CATEGORIES)}).to_numpy()
    X = feature_frame(test)
    pb = joblib.load(C.BINARY_MODEL_DIR / "pipeline.joblib").predict_proba(X)[:, 1] >= 0.5
    pm = joblib.load(C.MULTI_MODEL_DIR / "pipeline.joblib").predict(X)
    labels = list(range(len(C.ATTACK_CATEGORIES)))

    def scores(mask):
        if mask.sum() == 0:
            return {"f1_binary": None, "f1_macro": None}
        return {"f1_binary": float(f1_score(yb[mask], pb[mask], zero_division=0)),
                "f1_macro": float(f1_score(ym[mask], pm[mask], average="macro", labels=labels, zero_division=0))}
    rows = [{"precision": "tout le test", "pct_seen": None, "n_seen": None, "n_unseen": int(len(test)),
             **scores(np.ones(len(test), bool))}]
    for d, lab in ((None, "valeurs exactes"), (3, "3 chiffres"), (2, "2 chiffres"), (1, "1 chiffre")):
        seen = np.isin(coarse_hash(test, d), coarse_hash(train, d))
        rows.append({"precision": lab, "pct_seen": float(seen.mean()), "n_seen": int(seen.sum()),
                     "n_unseen": int((~seen).sum()), **scores(~seen)})
        print(f"  {lab:<16} déjà vus {seen.mean():6.1%} ; sur le reste : F1={rows[-1]['f1_binary']:.4f} "
              f"F1-macro={rows[-1]['f1_macro']:.4f}")
    pd.DataFrame(rows).to_csv(C.METRICS_DIR / "near_duplicates.csv", index=False)
    htr, hte = coarse_hash(train, None), coarse_hash(test, None)
    seen = np.isin(hte, htr)
    known = set(zip(htr, train[C.TARGET_MULTI]))
    same = sum((h, c) in known for h, c in zip(hte, test[C.TARGET_MULTI]))
    models = []
    for key, m in reg["models"]["full"]["multiclass"].items():
        path = C.ALL_MODELS_DIR / m["file"]
        if key == "zero_r" or not path.exists():
            continue
        p = joblib.load(path).predict(X)
        models.append({"key": key, "name": m["name"], "deployed": key == reg["best"]["full"]["multiclass"],
                       "f1_macro_all": float(f1_score(ym, p, average="macro", labels=labels, zero_division=0)),
                       "f1_macro_unseen": float(f1_score(ym[~seen], p[~seen], average="macro", labels=labels, zero_division=0)),
                       "accuracy_unseen": float((p[~seen] == ym[~seen]).mean()),
                       "accuracy_seen": float((p[seen] == ym[seen]).mean()) if seen.any() else None})
    models.sort(key=lambda r: -r["f1_macro_unseen"])
    pd.DataFrame(models).to_csv(C.METRICS_DIR / "repeated_vectors.csv", index=False)
    print(f"  {int(seen.sum())} vecteurs du test déjà vus, dont {same} avec la même étiquette ; meilleur sur les jamais "
          f"vus : {models[0]['name']} ({models[0]['f1_macro_unseen']:.4f})")
    return {"rows": rows, "models": models, "n_seen": int(seen.sum()), "n_seen_same_label": int(same)}


# --------------------------------------------------------------------------- 12
def subgroups(test: pd.DataFrame) -> dict:
    """Sortie : subgroup_performance.csv (groupes d'au moins MIN_GROUP flux)."""
    X, y = feature_frame(test), test[C.TARGET_BINARY].to_numpy()
    pred = (joblib.load(C.BINARY_MODEL_DIR / "pipeline.joblib").predict_proba(X)[:, 1] >= 0.5).astype(int)
    ym = test[C.TARGET_MULTI].map({c: i for i, c in enumerate(C.ATTACK_CATEGORIES)}).to_numpy()
    pm = joblib.load(C.MULTI_MODEL_DIR / "pipeline.joblib").predict(X)
    total = X["sbytes"].fillna(0) + X["dbytes"].fillna(0)
    axes = {"proto": X["proto"], "service": X["service"], "state": X["state"],
            "taille du flux": pd.cut(total, [-1, 500, 2000, 10000, 100000, np.inf],
                                     labels=["≤ 500 o", "500 o – 2 ko", "2 – 10 ko", "10 – 100 ko", "> 100 ko"]).astype(str),
            "TTL source": X["sttl"].fillna(0).astype(int).astype(str)}
    rows = []
    for axis, s in axes.items():
        s = s.astype(str).to_numpy()
        for g, n in pd.Series(s).value_counts().items():
            if n < MIN_GROUP:
                continue
            m = s == g
            att = m & (y == 1)
            rows.append({"axis": axis, "group": g, "n": int(n), "pct_attacks": float(y[m].mean()), **_bin(y[m], pred[m]),
                         "attack_type_accuracy": float((pm[att] == ym[att]).mean()) if att.sum() >= MIN_GROUP else None})
    pd.DataFrame(rows).to_csv(C.METRICS_DIR / "subgroup_performance.csv", index=False)
    big = [r for r in rows if r["fpr"] is not None and r["n"] * (1 - r["pct_attacks"]) >= MIN_GROUP]
    worst = max(big, key=lambda r: r["fpr"])
    print(f"  {len(rows)} groupes ; pire FPR : {worst['axis']}={worst['group']} ({worst['fpr']:.1%})")
    return {"rows": rows, "min_group": MIN_GROUP, "worst_fpr": worst}


# --------------------------------------------------------------------------- 13
class RuleDetector:
    """Alerte si l'une des ``k`` meilleures règles « antécédent ⇒ attaque » s'applique au flux.

    Les seuils de discrétisation (terciles) sont appris sur l'entraînement puis figés : un flux isolé est
    classable, contrairement à ``association.discretize`` qui utilise les rangs de tout l'échantillon."""

    def __init__(self, bins: int = 3, min_support: float = 0.01, min_confidence: float = 0.95):
        self.bins, self.min_support, self.min_confidence = bins, min_support, min_confidence

    def _items(self, df: pd.DataFrame) -> pd.DataFrame:
        from src.unsupervised import association as AR
        out = {}
        for c in AR.DEFAULT_NUMERIC:
            b = np.searchsorted(self.edges[c], pd.to_numeric(df[c], errors="coerce").fillna(0), side="left")
            out[c] = [f"{c}∈T{i + 1}" for i in b]
        for c in AR.DEFAULT_CATEG:
            v = df[c].astype(str)
            out[c] = (c + "=" + v.where(v.isin(self.cats[c]), "autre")).to_numpy()
        return pd.DataFrame(out)

    def fit(self, df: pd.DataFrame, y: np.ndarray) -> RuleDetector:
        from src.unsupervised import association as AR
        q = np.linspace(0, 1, self.bins + 1)[1:-1]
        self.edges = {c: np.unique(df[c].astype(float).quantile(q)) for c in AR.DEFAULT_NUMERIC}
        self.cats = {c: set(df[c].astype(str).value_counts().index[:6]) for c in AR.DEFAULT_CATEG}
        items = self._items(df)
        # seules les règles vers « attaque » comptent : on cherche les motifs fréquents parmi les attaques,
        # puis leur confiance sur l'ensemble des flux
        y = np.asarray(y)
        att = [frozenset(r) for r in items[y == 1].to_numpy()]
        freq = AR.apriori(att, min_support=self.min_support / max(y.mean(), 1e-9), max_len=3)
        M = {it: (items == it).any(axis=1).to_numpy() for it in {i for s in freq for i in s}}
        rules: list[tuple] = []
        for s in freq:
            hit = np.logical_and.reduce([M[i] for i in s])
            conf = float(y[hit].mean())
            if conf >= self.min_confidence:
                rules.append((s, conf, float(hit.mean())))
        # sélection gloutonne : à chaque étape, la règle qui couvre le plus d'attaques pas encore couvertes
        self.rules: list[dict] = []
        covered = np.zeros(len(y), bool)
        masks = [(s, conf, sup, np.logical_and.reduce([M[i] for i in s])) for s, conf, sup in rules]
        while masks and len(self.rules) < 40:
            s, conf, sup, hit = max(masks, key=lambda r: ((r[3] & ~covered & (y == 1)).sum()
                                                          - (r[3] & ~covered & (y == 0)).sum(), r[1]))
            gain = int((hit & ~covered & (y == 1)).sum() - (hit & ~covered & (y == 0)).sum())
            if gain <= 0:
                break
            self.rules.append({"rule": " ∧ ".join(sorted(s)), "items": sorted(s), "confidence": conf,
                               "support": sup, "gain": gain})
            covered |= hit
            masks = [m for m in masks if m[0] != s]
        self.n_candidates = len(rules)
        return self

    def predict(self, df: pd.DataFrame, k: int | None = None) -> np.ndarray:
        items = self._items(df)
        hit = np.zeros(len(df), bool)
        for r in self.rules[:k]:
            hit |= np.logical_and.reduce([(items == i).any(axis=1).to_numpy() for i in r["items"]])
        return hit.astype(int)


def rule_detector(train: pd.DataFrame, test: pd.DataFrame, reg: dict, n_max: int = 15000) -> dict:
    """Sortie : rule_detector.csv. Le nombre de règles est choisi sur une partie du train mise de côté."""
    fit, val = train_test_split(train, train_size=min(n_max, int(0.7 * len(train))), random_state=RS,
                                stratify=train[C.TARGET_BINARY])
    det = RuleDetector().fit(fit, fit[C.TARGET_BINARY].to_numpy())
    yv, yt = val[C.TARGET_BINARY].to_numpy(), test[C.TARGET_BINARY].to_numpy()
    ks = range(1, len(det.rules) + 1)
    f1s = [f1_score(yv, det.predict(val, k), zero_division=0) for k in ks]
    k = int(np.argmax(f1s)) + 1 if f1s else 0
    rows = [{"name": f"Règles Apriori ({k} règles)", **_bin(yt, det.predict(test, k))}]
    single = (test["ct_state_ttl"].fillna(0) > 0).astype(int)
    rows.append({"name": "Règle unique : ct_state_ttl > 0", **_bin(yt, single)})
    for key in ("zero_r", "decision_tree", reg["best"]["full"]["binary"]):
        r = next((x for x in reg["metrics"]["full"]["binary"] if x["key"] == key), None)
        if r:
            rows.append({"name": r["model"], "precision": r["precision"], "recall": r["recall"], "f1": r["f1"],
                         "fpr": r["false_alarm_rate"]})
    pd.DataFrame(rows).to_csv(C.METRICS_DIR / "rule_detector.csv", index=False)
    print(f"  {det.n_candidates} règles candidates, {k} retenues : F1={rows[0]['f1']:.4f} ; "
          f"règle unique : F1={rows[1]['f1']:.4f}")
    return {"rows": rows, "k": k, "n_candidates": det.n_candidates, "n_fit": int(len(fit)),
            "rules": [{x: r[x] for x in ("rule", "confidence", "support", "gain")} for r in det.rules[:k]]}


# --------------------------------------------------------------------------- 14
def _hierarchical_predict(gate, family, X) -> np.ndarray:
    """0 = Normal si la première étape ne détecte rien, sinon la famille la plus probable (indices 1 à 9)."""
    out = np.zeros(len(X), int)
    att = gate.predict(X) == 1
    if att.any():
        out[att] = family.predict(X[att]) + 1
    return out


def hierarchical(train: pd.DataFrame, test: pd.DataFrame, reg: dict, n_cv: int = 15000) -> dict:
    """Sorties : hierarchical.csv, reject_option.csv. Mêmes plis et même sous-échantillon que la sélection
    des modèles (src.train) : les scores CV sont directement comparables à ceux du registre."""
    from src.run_robustness import tuned_pipeline
    from src.train import _subsample
    idx = {c: i for i, c in enumerate(C.ATTACK_CATEGORIES)}
    X, Xt = feature_frame(train), feature_frame(test)
    y, yt = train[C.TARGET_MULTI].map(idx).to_numpy(), test[C.TARGET_MULTI].map(idx).to_numpy()
    labels = list(range(len(C.ATTACK_CATEGORIES)))

    def fit(Xa, ya) -> tuple[Any, Any]:
        gate = tuned_pipeline("binary", "xgboost", reg).fit(Xa, (ya > 0).astype(int))
        m = ya > 0
        return gate, tuned_pipeline("multiclass", "xgboost", reg).fit(Xa[m], ya[m] - 1)
    Xc, yc = _subsample(X, y, n_cv, seed=7)
    cv = StratifiedKFold(C.CV_FOLDS, shuffle=True, random_state=RS)
    folds = [float(f1_score(yc[va], _hierarchical_predict(*fit(Xc.iloc[tr], yc[tr]), Xc.iloc[va]),
                            average="macro", labels=labels, zero_division=0)) for tr, va in cv.split(Xc, yc)]
    pred = _hierarchical_predict(*fit(X, y), Xt)
    rows = [{"name": "Hiérarchique (XGBoost → XGBoost)", "cv_mean": float(np.mean(folds)), "cv_std": float(np.std(folds)),
             "test_f1_macro": float(f1_score(yt, pred, average="macro", labels=labels, zero_division=0)), "deployed": False}]
    best = reg["best"]["full"]["multiclass"]
    for key in dict.fromkeys(("xgboost", best)):
        r = next(x for x in reg["metrics"]["full"]["multiclass"] if x["key"] == key)
        rows.append({"name": r["model"], "cv_mean": r.get("cv_common_mean", r["cv_mean"]),
                     "cv_std": r.get("cv_common_std", r["cv_std"]), "test_f1_macro": r["f1_macro"], "deployed": key == best})
    pd.DataFrame(rows).to_csv(C.METRICS_DIR / "hierarchical.csv", index=False)
    proba = joblib.load(C.MULTI_MODEL_DIR / "pipeline.joblib").predict_proba(Xt)
    conf, pm = proba.max(axis=1), proba.argmax(axis=1)
    att = yt > 0
    reject = []
    for t in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        keep = conf >= t
        reject.append({"min_confidence": t, "coverage": float(keep.mean()), "coverage_attacks": float(keep[att].mean()),
                       "accuracy": float((pm[keep] == yt[keep]).mean()),
                       "accuracy_attacks": float((pm[keep & att] == yt[keep & att]).mean()) if (keep & att).any() else None})
    pd.DataFrame(reject).to_csv(C.METRICS_DIR / "reject_option.csv", index=False)
    print("  " + " ; ".join(f"{r['name']} : CV {r['cv_mean']:.4f}, test {r['test_f1_macro']:.4f}" for r in rows))
    return {"rows": rows, "reject": reject, "cv_rows": int(len(Xc))}
