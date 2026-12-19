"""Page « Trafic réel » : résultats de l'étude et analyse d'une capture par conversation."""
from __future__ import annotations

import json
import math
import re
import time
import urllib.request
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.real import corpus as R
from src.real import models as M
from src.real.sessions import DESCRIPTIONS, FEATURE_GROUPS, RANK_MAX, pcap_to_sessions

MAX_ROWS = 5000
MAX_PCAP_MB = 300
MAX_ZIP_MB = 60
SITE = "https://www.malware-traffic-analysis.net/"
KEYS = ["srcip", "dstip", "dsport", "proto"]


def results() -> dict:
    p = C.METRICS_DIR / "real_traffic.json"
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8")) | {"descriptions": DESCRIPTIONS, "groups": FEATURE_GROUPS,
                                                        "available": list(M.registry().get("models", {}))}


def clues(r) -> list[str]:
    """Faits observés qui méritent un examen. Ce sont des constats sur la conversation, pas une explication du modèle."""
    out = []
    if r.gap_mad < 0.15 and r.n_conn >= 5 and r.gap_median > 2:
        out.append(f"connexions régulières toutes les {r.gap_median:.0f} s (médiane)")
    if r.cert_selfsigned == 1:
        out.append("certificat auto-signé")
    if r.port_mismatch == 1:
        out.append("protocole inattendu pour ce port")
    if not r.dns_resolved and not r.domain:
        out.append("adresse IP contactée sans nom de domaine")
    elif r.dom_rank >= math.log10(RANK_MAX):
        out.append("domaine hors des 50 000 plus visités")
    if r.http_exe == 1:
        out.append("exécutable Windows téléchargé en clair")
    if r.is_http and r.http_ua < 0.5:
        out.append("requête HTTP sans User-Agent")
    if r.is_http and r.http_post > 0.5 and r.http_host_ip == 1:
        out.append("envois HTTP POST vers une adresse IP")
    if r.is_tls and r.tls_sni == 0:
        out.append("TLS sans nom de serveur")
    if r.fail_ratio > 0.8 and r.n_conn >= 3:
        out.append("connexions répétées sans réponse")
    return out


@lru_cache(maxsize=1)
def labelled() -> pd.DataFrame:
    """Conversations étiquetées des exercices de test (jamais utilisés à l'entraînement)."""
    out = []
    for f in ("test", "external"):
        p = C.PROCESSED_DIR / "real" / f"{f}.csv"
        if p.exists():
            d = pd.read_csv(p, usecols=[*KEYS, "start", "source", "capture", "label"], low_memory=False)
            out.append(d[d["source"].isin(["exercises", "external_2024"])])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=[*KEYS, "start", "source", "capture", "label"])


def exercises() -> list[dict]:
    d = labelled()
    return [{"date": c, "conversations": len(g), "malicious": int(g["label"].sum()), "page": f"{SITE}{c.replace('-', '/')}/index.html",
             "zip": zip_url(c)} for c, g in sorted(d.groupby("capture"), reverse=True)]


def zip_url(day: str) -> str:
    return f"{SITE}{day.replace('-', '/')}/{day}-traffic-analysis-exercise.pcap.zip"


def official_zip(day: str) -> bytes:
    """Zip chiffré d'origine : copie locale si elle existe, sinon site de l'auteur. Seules les dates connues sont acceptées."""
    if day not in {e["date"] for e in exercises()}:
        raise ValueError("Exercice inconnu.")
    local = R.REAL_DIR / "exercises" / day / zip_url(day).rsplit("/", 1)[1]
    if local.exists():
        return local.read_bytes()
    try:
        with urllib.request.urlopen(urllib.request.Request(zip_url(day), headers={"User-Agent": "Mozilla/5.0 (student NIDS project)"}), timeout=90) as r:
            data = r.read(MAX_ZIP_MB * 1_000_000 + 1)
    except OSError as e:
        raise RuntimeError(f"Téléchargement impossible ({e}). Récupérez le zip à la main et déposez-le : {zip_url(day)}") from e
    if len(data) > MAX_ZIP_MB * 1_000_000:
        raise ValueError("Archive trop volumineuse.")
    return data


def read_capture(data: bytes, filename: str) -> bytes:
    """Octets du PCAP. Un zip chiffré est ouvert en mémoire : un PCAP malveillant n'est jamais écrit sur le disque."""
    if not filename.lower().endswith(".zip"):
        return data
    import pyzipper
    day = re.search(r"20\d\d-\d\d-\d\d", filename)
    try:
        caps = R.unzip_pcaps(data, day.group(0) if day else "", MAX_PCAP_MB)
    except (OSError, RuntimeError, ValueError, pyzipper.BadZipFile) as e:
        raise ValueError(f"Archive illisible : {e}") from e
    if not caps:
        raise ValueError("Aucune capture lisible dans ce zip (mots de passe essayés : « infected » et « infected_AAAAMMJJ », la date étant lue dans le nom du fichier).")
    return max(caps, key=lambda x: len(x[1]))[1]


def add_truth(df: pd.DataFrame, filename: str) -> dict | None:
    """Ajoute ``truth`` (1, 0 ou absent) si le fichier est un exercice de test connu, et compte les bonnes réponses."""
    day = re.search(r"20\d\d-\d\d-\d\d", filename)
    ref = labelled()
    ref = ref[ref["capture"].eq(day.group(0))] if day else ref.iloc[:0]
    known = {}
    for r in ref.itertuples():
        known.setdefault((r.srcip, r.dstip, int(r.dsport), r.proto), []).append((r.start, r.label))
    df["truth"] = [next((float(lab) for s, lab in known.get((r.srcip, r.dstip, int(r.dsport), r.proto), []) if abs(s - r.start) < 0.01), np.nan)
                   for r in df.itertuples()]
    if df["truth"].notna().sum() < 0.5 * max(len(ref), 1):           # même date dans le nom, mais autre capture
        df["truth"] = np.nan
        return None
    a, t = df["alert"], df["truth"]
    return {"exercise": day.group(0), "tp": int((a & t.eq(1)).sum()), "fn": int((~a & t.eq(1)).sum()), "fp": int((a & t.eq(0)).sum()),
            "tn": int((~a & t.eq(0)).sum()), "unlabelled": int(t.isna().sum())}


def analyze(src: bytes | Path, filename: str, model: str | None = None, mode: str = "balanced") -> dict:
    if mode not in ("balanced", "strict"):
        raise ValueError("Mode inconnu : « balanced » ou « strict ».")
    if not M.registry():
        raise RuntimeError("Modèles « trafic réel » absents : lancez python -m src.real.train.")
    t = time.time()
    df = pcap_to_sessions(read_capture(src, filename) if isinstance(src, bytes) else src)
    if df.empty:
        raise ValueError("Aucune conversation avec un serveur externe dans cette capture : les modèles « trafic réel » n'analysent que celles-ci.")
    df["domain"] = df["domain"].fillna("")
    t1 = time.time()
    p, thr, key = M.predict(df, model, mode)
    df["score"], df["alert"] = p, p >= thr
    truth = add_truth(df, filename)
    hosts = (df.groupby("srcip").agg(conversations=("alert", "size"), alerts=("alert", "sum"), score=("score", "max"),
                                     servers=("dstip", "nunique")).sort_values(["alerts", "score"], ascending=False).head(50).reset_index())
    t0 = float(df["start"].min())
    top = df.sort_values("score", ascending=False).head(MAX_ROWS)
    rows = [{"client": r.srcip, "server": r.dstip, "port": int(r.dsport), "proto": r.proto, "domain": r.domain, "start": round(r.start - t0, 1),
             "duration": round(r.end - r.start, 1), "n_conn": int(r.n_conn), "out_bytes": int(r.out_bytes), "in_bytes": int(r.in_bytes),
             "app": "TLS" if r.is_tls else "HTTP" if r.is_http else "autre", "score": round(float(r.score), 4), "alert": bool(r.alert),
             "truth": None if math.isnan(r.truth) else int(r.truth),
             "clues": clues(r)} for r in top.itertuples()]
    hosts["alerts"] = hosts["alerts"].astype(int)
    return {"filename": filename, "model": key, "model_name": M.registry()["models"][key]["name"], "mode": mode, "threshold": thr, "truth": truth,
            "n": len(df), "n_alerts": int(df["alert"].sum()), "n_clients": int(df["srcip"].nunique()),
            "n_clients_alert": int(df.loc[df["alert"], "srcip"].nunique()), "extraction_s": round(t1 - t, 2),
            "prediction_s": round(time.time() - t1, 3), "truncated": len(df) > MAX_ROWS,
            "hosts": hosts.replace({np.nan: None}).round(4).to_dict("records"), "rows": rows}
