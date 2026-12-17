"""Priorité des alertes et dérive d'une capture par rapport à l'entraînement (pages Analyse PCAP et lot)."""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src import config as C
from src.preprocessing import clean_dataframe, feature_frame

# Gravité relative de chaque famille si l'attaque réussit. Choix d'analyste (ordre de grandeur), pas un résultat appris.
CATEGORY_RISK = {"Worms": 1.0, "Shellcode": 1.0, "Backdoor": 1.0, "Exploits": 0.9, "DoS": 0.8, "Generic": 0.6,
                 "Analysis": 0.5, "Fuzzers": 0.5, "Reconnaissance": 0.4}
MAX_SCORED = 20_000        # au-delà, le score d'anomalie n'est pas calculé (temps de réponse)
MIN_FLOWS_DRIFT = 100      # en dessous, le PSI mesure surtout le hasard de l'échantillon


def add_priority(pred: pd.DataFrame, um: dict | None) -> pd.DataFrame:
    """Ajoute ``score_anomalie`` (0 à 1, 1 = au moins le seuil d'anomalie) et ``priorite``.

    priorité = P(attaque) × gravité de la famille × (0,5 + 0,5 × score d'anomalie)"""
    out = pred.copy()
    anomaly = np.full(len(out), np.nan)
    if um is not None and len(out):
        head = out.iloc[:MAX_SCORED]
        Z = um["pca"].transform(um["prep"].transform(feature_frame(clean_dataframe(head))))
        anomaly[:len(head)] = np.clip(-um["iforest"].score_samples(Z) / um["iforest_threshold"], 0, 1)
    out["score_anomalie"] = anomaly
    risk = out["categorie_attaque"].map(CATEGORY_RISK).fillna(0.5).astype(float)
    # sans score d'anomalie : valeur neutre 0,5
    out["priorite"] = out["proba_attaque"] * risk * (0.5 + 0.5 * pd.Series(anomaly, index=out.index).fillna(0.5))
    return out


def precision_recall_at(priority: np.ndarray, truth: np.ndarray, n: int) -> tuple[float, float]:
    """Précision et rappel si l'analyste n'examine que les ``n`` flux les plus prioritaires."""
    truth = np.asarray(truth).astype(int)
    top = np.argsort(-np.asarray(priority), kind="stable")[:n]
    hits = truth[top].sum()
    return float(hits / max(len(top), 1)), float(hits / max(truth.sum(), 1))


@lru_cache(maxsize=1)
def reference_sample(n: int = 10_000) -> pd.DataFrame:
    """Échantillon des features d'entraînement servant de référence (léger en mémoire)."""
    df = pd.read_csv(C.TRAIN_FILE, usecols=C.FEATURES, low_memory=False)
    return feature_frame(df.sample(min(n, len(df)), random_state=C.RANDOM_STATE))


def capture_drift(flows: pd.DataFrame, profile: str = "full") -> dict:
    """PSI et Kolmogorov-Smirnov de chaque feature entre la capture et l'entraînement.

    ``level`` : ok (moins de 20 % des features en dérive), moderate (20 à 50 %), high (au-delà)."""
    from src.run_robustness import psi
    if not C.TRAIN_FILE.exists():
        return {"status": "unavailable"}
    if len(flows) < MIN_FLOWS_DRIFT:
        return {"status": "too_few", "n": int(len(flows)), "min": MIN_FLOWS_DRIFT}
    ref, cur = reference_sample(), feature_frame(clean_dataframe(flows))
    feats = [f for f in C.FEATURES if profile == "full" or f not in C.TTL_FEATURES]
    rows: list[dict[str, Any]] = []
    for f in feats:
        if not cur[f].notna().any():
            continue
        numeric = f in C.NUMERIC_FEATURES
        rows.append({"feature": f, "psi": psi(ref[f], cur[f]),
                     "ks": float(ks_2samp(ref[f].dropna(), cur[f].dropna(), method="asymp").statistic) if numeric else None,
                     "median_train": float(ref[f].median()) if numeric else None,
                     "median_capture": float(cur[f].median()) if numeric else None})
    rows.sort(key=lambda r: -r["psi"])
    drifted = [r["feature"] for r in rows if r["psi"] > 0.25]
    share = len(drifted) / max(len(rows), 1)
    return {"status": "ok", "n": int(len(flows)), "n_drift": len(drifted), "n_features": len(rows), "share": share,
            "level": "high" if share > 0.5 else "moderate" if share >= 0.2 else "ok",
            "ttl_drift": [f for f in drifted if f in C.TTL_FEATURES], "top": rows[:8]}
