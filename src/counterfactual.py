"""Contrefactuel : petit nombre de changements qui inverse la décision du modèle pour un flux.

Recherche gloutonne : à chaque étape, on essaie de déplacer chaque feature numérique vers des valeurs courantes de la
classe opposée (quantiles de l'entraînement, donc toujours >= 0) et on garde le changement le plus efficace. Les
changements devenus inutiles sont retirés, les autres réduits par dichotomie. C'est une explication du modèle : les
features modifiées une à une ne décrivent pas forcément un flux réseau réalisable.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import pandas as pd

from src import config as C

QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


@lru_cache(maxsize=1)
def class_quantiles() -> dict[int, pd.DataFrame]:
    df = pd.read_csv(C.TRAIN_FILE, usecols=C.NUMERIC_FEATURES + [C.TARGET_BINARY], low_memory=False)
    # « nearest » : valeurs réellement observées (un TTL de 157,5 n'existe pas)
    return {k: g[C.NUMERIC_FEATURES].quantile(list(QUANTILES), interpolation="nearest")
            for k, g in df.groupby(C.TARGET_BINARY)}


def find(values: dict, model_key: str | None = None, profile: str = "full", threshold: float = 0.5,
         exclude_ttl: bool = False, max_changes: int = 5) -> dict:
    from src.models import predict_proba_frame
    from src.preprocessing import clean_dataframe

    def proba(rows: list[dict]):
        return predict_proba_frame(clean_dataframe(pd.DataFrame(rows)), "binary", model_key, profile)[0][:, 1]

    base: dict[str, Any] = {c: values.get(c) for c in C.FEATURES}
    p0 = float(proba([base])[0])
    label = int(p0 >= threshold)

    def flipped(p: float) -> bool:
        return (p < threshold) if label else (p >= threshold)

    q = class_quantiles()[1 - label]
    banned = set(C.TTL_FEATURES) if exclude_ttl or profile == "portable" else set()
    feats = [f for f in C.NUMERIC_FEATURES if f not in banned and base[f] not in (None, "")]
    for f in feats:
        base[f] = float(base[f])
    cur, p = dict(base), p0
    changed: list[str] = []
    while not flipped(p) and len(changed) < max_changes:
        cand = [(f, float(v)) for f in feats if f not in changed for v in sorted(set(q[f])) if float(v) != cur[f]]
        if not cand:
            break
        ps = proba([{**cur, f: v} for f, v in cand])
        i = int(ps.argmin() if label else ps.argmax())
        if (ps[i] >= p - 1e-6) if label else (ps[i] <= p + 1e-6):
            break                                   # plus aucun progrès
        cur[cand[i][0]], p = cand[i][1], float(ps[i])
        changed.append(cand[i][0])
    if flipped(p):
        for f in list(changed):
            if len(changed) > 1 and flipped(float(proba([{**cur, f: base[f]}])[0])):
                cur[f] = base[f]                    # changement devenu inutile
                changed.remove(f)
        for f in changed:
            whole = base[f].is_integer() and cur[f].is_integer()
            lo, hi = base[f], cur[f]                # hi inverse la décision, lo non
            for _ in range(12):
                mid = (lo + hi) / 2
                mid = float(round(mid)) if whole else mid
                if mid in (lo, hi):
                    break
                if flipped(float(proba([{**cur, f: mid}])[0])):
                    hi = mid
                else:
                    lo = mid
            cur[f] = hi
        p = float(proba([cur])[0])
    return {"found": bool(flipped(p)), "proba_before": p0, "proba_after": p, "label_before": label, "threshold": threshold,
            "changes": [{"feature": f, "from": base[f], "to": cur[f],
                         "description": C.FEATURE_DESCRIPTIONS.get(f, "")} for f in changed]}
