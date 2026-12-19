"""Construit data/processed/real/{train,test,external}.csv à partir des captures (python -m src.real.build).

Partition par CAPTURE et par DATE (jamais ligne par ligne) : les conversations d'une même capture se ressemblent, les
répartir des deux côtés gonflerait les scores. ``test`` = captures les plus récentes de chaque source ; ``external`` = les
quatre exercices de 2024 étiquetés à la main. Aucun des deux ne sert à choisir un modèle, des variables ou un seuil.
"""
from __future__ import annotations

import concurrent.futures as cf
import html
import io
import json
import math
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd

from src import config as C
from src.real import corpus as R
from src.real import sessions as S

OUT_DIR = C.PROCESSED_DIR / "real"
CAP_PER_CAPTURE = 400           # une grosse capture ne doit pas dominer l'apprentissage
TOP_AMBIGUOUS = 1000            # domaines du top mondial contactés par une machine infectée : ambigus
WORKERS = int(os.environ.get("NIDS_JOBS", "3"))
META = ["source", "capture", "family", "date", "label"]
TEST_FROM = {"exercises": "2025-01-01", "mta_2014": "2099", "mta_2015": "2015-08-01", "ctu_normal": "2017-07-01", "ctu_malware": "2017-07-01", "infections": "2024-01-01"}
CTU = {"42": ("Neris", "2011-08-10"), "43": ("Neris", "2011-08-11"), "46": ("Virut", "2011-08-15"), "47": ("DonBot", "2011-08-16"),
       "48": ("Sogou", "2011-08-16"), "49": ("Murlo", "2011-08-16"), "90": ("Conficker", "2009-09-08"), "91": ("Conficker", "2012-05-29"),
       "156": ("Inconnu", "2016-04-29"), "170": ("Necurse", "2016-07-12"), "219": ("Kovter", "2017-02-14"), "224": ("Gootkit", "2017-02-27"),
       "228": ("Dridex", "2017-02-27"), "230": ("Bladabindi", "2017-03-08"), "254": ("WannaCry", "2017-05-15"), "285": ("WannaCry", "2017-07-11"),
       "310": ("Yakes", "2017-08-16"), "312": ("Zbot", "2017-08-16"), "314": ("Upatre", "2017-08-16"), "315": ("Graftor", "2017-08-16"),
       "367": ("CoinMiner", "2018-10-09")}


def answers(date: str, d: Path) -> str:
    """Texte des corrigés et alertes d'un exercice (PDF, TXT et pages de réponses), lu en mémoire."""
    from pypdf import PdfReader
    parts = []
    for f in sorted(d.iterdir()):
        n, files = f.name.lower(), []
        if f.suffix == ".zip" and ("answer" in n or "alert" in n):
            files = R.unzip(f, date)
        elif f.suffix in (".pdf", ".txt"):
            files = [(f.name, f.read_bytes())]
        elif f.suffix in (".html", ".htm"):
            files = [(f.name, re.sub(rb"<[^>]+>", b" ", f.read_bytes()))]
        for name, b in files:
            if name.lower().endswith(".pdf"):
                try:
                    parts.append("\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(b)).pages))
                except Exception:  # noqa: BLE001 — PDF illisible : les autres documents restent
                    continue
            elif not name.lower().endswith((".pcap", ".pcapng", ".cap")):
                parts.append(html.unescape(b.decode("utf-8", "replace")))
    return "\n".join(parts)


def infection_text(d: Path, day: str) -> str:
    """Page et notes « IOC » d'une infection : la liste des serveurs malveillants donnée par l'auteur."""
    parts = []
    for f in sorted(d.iterdir()):
        if f.suffix == ".html":
            parts.append(html.unescape(re.sub(r"<[^>]+>", " ", f.read_text("utf-8", "replace"))))
        elif f.suffix == ".txt":
            parts.append(f.read_text("utf-8", "replace"))
        elif f.suffix == ".zip" and "pcap" not in f.name.lower():
            parts += [b.decode("utf-8", "replace") for _, b in R.unzip(f, day)]
    return "\n".join(parts)


def tasks() -> list[tuple]:
    """(source, groupe, cache, chemin, date, famille)"""
    out = []
    for f in sorted((R.REAL_DIR / "ctu_normal").glob("*.pcap")):
        m = re.search(r"(20\d\d)[-_](\d\d)[-_](\d\d)", f.name)
        out.append(("ctu_normal", f.stem, f.stem, str(f), "-".join(m.groups()) if m else "2015-09-08" if "Mixed" in f.name else "2018-05-07", "Normal"))
    for f in sorted((R.REAL_DIR / "ctu_malware").glob("*.zip")):
        fam, date = CTU[re.search(r"Botnet-(\d+)", f.name).group(1)]
        out.append(("ctu_malware", f.name[:-4], f.name[:-4], str(f), date, fam))
    for d in sorted((R.REAL_DIR / "exercises").iterdir()):
        if d.name not in R.EXTERNAL and any("pcap" in z.name.lower() for z in d.glob("*.zip")):
            out.append(("exercises", d.name, d.name, str(d), d.name, "exercice"))
    for ok in sorted((R.REAL_DIR / "infections").glob("*/ok")):
        d, day = ok.parent, ok.parent.name[:10]
        if day not in R.EXTERNAL and any("pcap" in z.name.lower() and "scans-and-probes" not in z.name for z in d.glob("*.zip")):
            out.append(("infections", f"inf_{day}", d.name, str(d), day, "infection"))
    for y in ("2014", "2015"):
        base = C.RAW_DIR / f"mta_pcaps_{y}"
        if (base / "labels.csv").exists():
            for i, r in pd.read_csv(base / "labels.csv").iterrows():
                s = str(r["date"])
                # captures d'un même jour = souvent la même campagne : un seul groupe
                out.append((f"mta_{y}", f"mta_{s}", f"{i:04d}", str(base / r["file"]), f"{s[:4]}-{s[4:6]}-{s[6:]}", r["family"]))
    return out


def _captures(source: str, path: str, date: str) -> list[tuple[str, Path | bytes]]:
    if source == "ctu_normal":
        return [(Path(path).name, Path(path))]
    if source == "ctu_malware":
        return R.unzip_pcaps(Path(path))
    if source in ("exercises", "infections"):
        return [x for z in sorted(Path(path).glob("*.zip")) if "pcap" in z.name.lower() for x in R.unzip_pcaps(z, date)]
    if "::" in path:                                  # fichier bloqué par l'antivirus : reste dans son zip chiffré
        z, member = path.split("::")
        want = member.split("|")[0].replace("\\", "/").rsplit("/", 1)[-1]
        return [x for x in R.unzip_pcaps(Path(z), date) if x[0] == want]
    return [(Path(path).name, Path(path))]


def process(task: tuple) -> dict:
    """Une capture -> conversations étiquetées (cache pickle) et un résumé."""
    source, group, key, path, date, family = task
    cache = R.CACHE_DIR / source / (re.sub(r"[^\w.-]", "_", key) + ".pkl")
    info = cache.with_suffix(".json")
    if cache.exists() and info.exists():
        return json.loads(info.read_text(encoding="utf-8"))
    t, out, frames, notes = time.time(), {"source": source, "capture": group, "key": key}, [], []
    try:
        text = answers(date, Path(path)) if source == "exercises" else infection_text(Path(path), date) if source == "infections" else ""
        for name, src in _captures(source, path, date):
            f = S.pcap_to_sessions(src)
            if f.empty:
                continue
            if source in ("exercises", "infections"):
                f["label"], note = R.label_exercise(f, text, R.dns_answers(src))
                notes.append({"pcap": name, "conversations": len(f), **note})
                if not note["n_mal"]:                # aucun indicateur retrouvé : l'étiquette « normal » serait fausse
                    continue
                if source == "infections":            # serveur non cité : ni sain ni malveillant avec certitude
                    f = f[f["label"] == 1].copy()
            else:
                f["label"] = int(source != "ctu_normal")
            frames.append(f.assign(source=source, capture=group, family=family, date=date))
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=[*S.IDS, *S.FEATURES, *META])
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(cache)
        out |= {"n": len(df), "malicious": int(df["label"].sum()), "seconds": round(time.time() - t, 1), "notes": notes}
        info.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:  # noqa: BLE001 — une capture illisible ne bloque pas le corpus
        out |= {"n": 0, "malicious": 0, "error": f"{type(e).__name__}: {e}"}
    return out


def external_pcap(date: str) -> Path:
    dirs = [C.RAW_DIR / "mta_exercises", Path(os.environ.get("NIDS_MTA_EXERCISES", "."))]
    for d in dirs:
        for p in sorted((d / date).glob("*.pcap")):
            return p
    raise FileNotFoundError(f"PCAP de l'exercice {date} introuvable (python scripts/eval_mta.py --exercises-dir data/raw/mta_exercises --download, ou NIDS_MTA_EXERCISES)")


def external() -> pd.DataFrame:
    """Les quatre exercices de 2024, étiquetés par la vérité terrain manuelle de scripts/eval_mta.py."""
    sys.path.insert(0, str(C.ROOT / "scripts"))
    from eval_mta import GROUND_TRUTH, dns_answers, label_flows
    out = []
    for date, gt in GROUND_TRUTH.items():
        pcap = external_pcap(date)
        f = S.pcap_to_sessions(pcap)
        lab = label_flows(f.assign(sport=0), gt, dns_answers(pcap))[0]
        f = f.assign(label=(lab == "malicious").astype(int), source="external_2024", capture=date, family=gt["malware"], date=date)
        out.append(f[(lab != "suspect").to_numpy()])
    return pd.concat(out, ignore_index=True)


def assemble() -> dict:
    rep: dict = {}
    frames = [pd.read_pickle(c) for c in sorted(R.CACHE_DIR.glob("*/*.pkl"))]
    df = pd.concat([f for f in frames if len(f)], ignore_index=True)
    rep["extracted"] = int(len(df))
    normal = df[df["source"] == "ctu_normal"]
    ips, doms = set(normal["dstip"]), set(normal["domain"]) - {""}
    infected = df["source"].isin(["ctu_malware", "mta_2014", "mta_2015", "infections"])
    amb = infected & (df["dstip"].isin(ips) | df["domain"].isin(doms) | df["dom_rank"].lt(math.log10(TOP_AMBIGUOUS)))
    silent = df["out_bytes"].add(df["in_bytes"]).eq(0) & df["fail_ratio"].lt(1)       # ni échange ni échec : aucune information
    rep |= {"ambiguous_removed": int(amb.sum()), "silent_removed": int((silent & ~amb).sum())}
    df = df[~amb & ~silent]
    n = len(df)
    df = df.drop_duplicates(subset=["capture", "label", *S.FEATURES])
    rep["duplicates_removed"] = int(n - len(df))
    df = df.sample(frac=1, random_state=C.RANDOM_STATE).groupby(["capture", "label"], sort=False).head(CAP_PER_CAPTURE).sort_index()
    test = df["date"] >= df["source"].map(TEST_FROM)
    parts = {"train": df[~test], "test": df[test], "external": external()}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # serveur malveillant déjà vu à l'entraînement : retiré du test (sinon on mesurerait une liste noire)
    bad = set(parts["train"].loc[parts["train"]["label"] == 1, "dstip"])
    for k in ("test", "external"):
        seen = (parts[k]["label"] == 1) & parts[k]["dstip"].isin(bad)
        rep[f"{k}_known_servers_removed"] = int(seen.sum())
        parts[k] = parts[k][~seen]
    for k, v in parts.items():
        v[[*S.IDS, *S.FEATURES, *META]].round(6).to_csv(OUT_DIR / f"{k}.csv", index=False)
        rep[k] = {"rows": len(v), "malicious": int(v["label"].sum()), "captures": int(v["capture"].nunique()),
                  "by_source": {s: {"captures": int(g["capture"].nunique()), "normal": int((g["label"] == 0).sum()),
                                    "malicious": int(g["label"].sum())} for s, g in v.groupby("source")}}
    (OUT_DIR / "metadata.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
    return rep


def main() -> None:
    n = 0
    with cf.ProcessPoolExecutor(WORKERS) as ex:
        for r in ex.map(process, tasks(), chunksize=1):
            n += 1
            if r.get("error") or not r["source"].startswith("mta_2"):
                print(f"{r['source']:12s} {r['capture'][:50]:50s} {r['n']:>6,} conversations {r['malicious']:>5,} malveillantes "
                      f"{r.get('seconds', '')} {r.get('error', '')}", flush=True)
    print(n, "captures")
    print(json.dumps(assemble(), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
