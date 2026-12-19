"""Modèles « trafic réel » : catalogue, recherche d'hyperparamètres, évaluation et prédiction.

Protocole :
* validation croisée à 5 plis **par capture** (aucune capture à cheval sur deux plis) ;
* le score de sélection (précision moyenne) ne porte que sur les exercices, seules captures où trafic normal et infection
  viennent du même réseau : un modèle qui reconnaîtrait seulement la provenance d'une capture n'y gagne rien ;
* seuils choisis sur ces prédictions hors-pli, jamais sur le test ni sur les exercices externes.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, ParameterSampler, StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config as C
from src.real.sessions import FEATURES

RS = C.RANDOM_STATE
DIR = C.MODELS_DIR / "real"
REGISTRY = DIR / "registry.json"
FOLDS = 5
# Malwares de 2009-2017 exclus de l'apprentissage : en validation croisée, ils dégradent la détection sur les exercices.
TRAIN_SOURCES = ("exercises", "infections", "ctu_normal")
MAX_FPR = 0.01                      # seuil « strict » : au plus 1 % de fausses alertes en validation croisée


class SignedLog(BaseEstimator, TransformerMixin):
    """sign(x)·log(1+|x|) : volumes et durées à queue lourde, pour les modèles à distance."""

    def fit(self, X, y=None):
        self.n_features_in_ = np.shape(X)[1]
        return self

    def transform(self, X):
        X = np.asarray(X, float)
        return np.sign(X) * np.log1p(np.abs(X))


class ScoreSVC(SVC):
    """SVC dont le score est sigmoïde(marge) : même classement que ``probability=True``, sans la calibration interne à
    5 plis, très coûteuse. Ce n'est pas une probabilité ; les seuils sont choisis en validation croisée sur ce score."""

    def predict_proba(self, X):
        s = 1 / (1 + np.exp(-np.clip(self.decision_function(X), -30, 30)))
        return np.column_stack([1 - s, s])


def _scaled(clf) -> Pipeline:
    # valeur absente = « sans objet » (pas de TLS, pas d'HTTP) : médiane + indicateur d'absence
    return Pipeline([("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)),
                     ("log", SignedLog()), ("scale", StandardScaler()), ("clf", clf)])


def _tree(clf) -> Pipeline:
    return Pipeline([("impute", SimpleImputer(strategy="constant", fill_value=-1, keep_empty_features=True)), ("clf", clf)])


@dataclass
class Spec:
    key: str
    name: str
    pipe: Pipeline
    grid: Any
    n_iter: int | None = None       # None = grille complète
    weighted: bool = True
    max_other: int | None = None    # plafond de lignes hors exercices (SVM : coût quadratique)


def specs() -> list[Spec]:
    cart = {"clf__min_samples_leaf": [1, 3, 8, 20], "clf__ccp_alpha": [0.0, 5e-4, 2e-3], "clf__max_depth": [6, 10, 16, None]}
    return [
        Spec("svm", "SVM (noyau RBF)", _scaled(ScoreSVC(cache_size=150)),
             {"clf__C": [1, 10, 50], "clf__gamma": ["scale", 0.003, 0.01]}, max_other=4000),
        Spec("knn", "K-NN", _scaled(KNeighborsClassifier()),
             {"clf__n_neighbors": [5, 11, 21, 41], "clf__weights": ["uniform", "distance"], "clf__p": [1, 2]}, weighted=False),
        Spec("xgboost", "XGBoost", _tree(XGBClassifier(random_state=RS, n_jobs=2, tree_method="hist", eval_metric="logloss")),
             {"clf__n_estimators": randint(150, 600), "clf__max_depth": randint(3, 8), "clf__learning_rate": loguniform(0.02, 0.2),
              "clf__subsample": uniform(0.6, 0.4), "clf__colsample_bytree": uniform(0.3, 0.6), "clf__min_child_weight": randint(1, 10),
              "clf__reg_lambda": loguniform(0.5, 20)}, 24),
        Spec("adaboost", "AdaBoost", _tree(AdaBoostClassifier(estimator=DecisionTreeClassifier(), random_state=RS)),
             {"clf__estimator__max_depth": [2, 3], "clf__n_estimators": [120], "clf__learning_rate": [0.3, 1.0]}),
        Spec("random_forest", "Random Forest", _tree(RandomForestClassifier(random_state=RS, n_jobs=2)),
             {"clf__n_estimators": [200], "clf__max_depth": [10, 16, None], "clf__min_samples_leaf": [1, 2, 5],
              "clf__max_features": ["sqrt", 0.15, 0.35]}, 8),
        Spec("cart_gini", "Arbre binaire CART (Gini)", _tree(DecisionTreeClassifier(criterion="gini", random_state=RS)), cart),
        Spec("cart_entropy", "Arbre binaire CART (entropie)", _tree(DecisionTreeClassifier(criterion="entropy", random_state=RS)), cart),
        Spec("cart_small", "Arbre binaire court (lisible, profondeur ≤ 4)", _tree(DecisionTreeClassifier(random_state=RS)),
             {"clf__max_depth": [3, 4], "clf__criterion": ["gini", "entropy"], "clf__min_samples_leaf": [10, 30, 60]}),
    ]


# ------------------------------------------------------------------------------------------- apprentissage
def weights(df: pd.DataFrame) -> np.ndarray:
    """Même poids total pour les deux classes et, dans une classe, pour chaque source."""
    n = df.groupby(["source", "label"])["label"].transform("size")
    k = df.groupby("label")["source"].transform("nunique")
    return (len(df) / (df["label"].nunique() * k * n)).to_numpy()


def fit(pipe: Pipeline, df: pd.DataFrame, weighted: bool, cols: list[str] = FEATURES, max_other: int | None = None) -> Pipeline:
    other = df[~df["source"].eq("exercises")]
    if max_other and len(other) > max_other:
        df = pd.concat([df[df["source"].eq("exercises")], other.sample(max_other, random_state=RS)])
    kw = {"clf__sample_weight": weights(df)} if weighted else {}
    return clone(pipe).fit(df[cols].to_numpy(float), df["label"].to_numpy(), **kw)


def folds(df: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    cv = StratifiedGroupKFold(FOLDS, shuffle=True, random_state=RS)
    strat = df["label"].astype(str) + df["source"].eq("exercises").astype(str)
    return list(cv.split(df, strat, df["capture"]))


def oof(pipe: Pipeline, df: pd.DataFrame, weighted: bool, cv, cols: list[str] = FEATURES, max_other: int | None = None) -> np.ndarray:
    p = np.zeros(len(df))
    for tr, va in cv:
        m = fit(pipe, df.iloc[tr], weighted, cols, max_other)
        p[va] = m.predict_proba(df.iloc[va][cols].to_numpy(float))[:, 1]
    return p


def score(df: pd.DataFrame, p: np.ndarray) -> float:
    e = df["source"].eq("exercises").to_numpy()
    return float(average_precision_score(df["label"].to_numpy()[e], p[e]))


def tune(s: Spec, df: pd.DataFrame, cv, jobs: int = 3) -> tuple[Pipeline, dict, np.ndarray, list[dict]]:
    cand = list(ParameterGrid(s.grid)) if s.n_iter is None else list(ParameterSampler(s.grid, s.n_iter, random_state=RS))
    res = joblib.Parallel(n_jobs=jobs, prefer="threads")(joblib.delayed(oof)(clone(s.pipe).set_params(**c), df, s.weighted, cv, max_other=s.max_other) for c in cand)
    sc = [score(df, p) for p in res]
    b = int(np.argmax(sc))
    return (clone(s.pipe).set_params(**cand[b]), cand[b], res[b],
            [{"params": {k: str(v) for k, v in c.items()}, "ap": x} for c, x in zip(cand, sc)])


def thresholds(df: pd.DataFrame, p: np.ndarray) -> dict:
    """``balanced`` : meilleur F1 hors-pli ; ``strict`` : meilleur rappel avec au plus MAX_FPR de fausses alertes."""
    e = df["source"].eq("exercises").to_numpy()
    y, q = df["label"].to_numpy()[e], p[e]
    grid = np.unique(np.quantile(q, np.linspace(0, 1, 1001)))
    m = [metrics(y, q, t) for t in grid]
    ok = [x for x in m if x["fpr"] <= MAX_FPR]
    return {"balanced": float(max(m, key=lambda x: x["f1"])["threshold"]),
            "strict": float(max(ok, key=lambda x: (x["recall"], -x["threshold"]))["threshold"]) if ok else 1.0}


def metrics(y: np.ndarray, p: np.ndarray, t: float) -> dict:
    a = p >= t
    tp, fp, fn, tn = int((a & (y == 1)).sum()), int((a & (y == 0)).sum()), int((~a & (y == 1)).sum()), int((~a & (y == 0)).sum())
    pr, rc = tp / (tp + fp) if tp + fp else 0.0, tp / (tp + fn) if tp + fn else 0.0
    return {"threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": pr, "recall": rc,
            "f1": 2 * pr * rc / (pr + rc) if pr + rc else 0.0, "fpr": fp / (fp + tn) if fp + tn else 0.0}


def evaluate(df: pd.DataFrame, p: np.ndarray, t: float, n_boot: int = 500) -> dict:
    """Métriques par conversation et par capture ; intervalles à 95 % par rééchantillonnage des captures."""
    y = df["label"].to_numpy()
    out = metrics(y, p, t)
    if 0 < y.sum() < len(y):
        out |= {"pr_auc": float(average_precision_score(y, p)), "roc_auc": float(roc_auc_score(y, p))}
    hit = df.assign(a=p >= t).groupby("capture").apply(lambda g: pd.Series({
        "infected": g["label"].any(), "found": (g["a"] & (g["label"] == 1)).any(), "fp": (g["a"] & (g["label"] == 0)).sum(), "n": len(g)}), include_groups=False)
    inf = hit[hit["infected"].astype(bool)]
    out |= {"captures": len(hit), "infected": len(inf), "infected_found": int(inf["found"].sum()), "fp_per_capture": float(hit["fp"].mean())}
    rng, caps = np.random.default_rng(RS), df["capture"].to_numpy()
    idx = {c: np.flatnonzero(caps == c) for c in hit.index}
    boot = []
    for _ in range(n_boot):
        i = np.concatenate([idx[c] for c in rng.choice(hit.index, len(hit))])
        m = metrics(y[i], p[i], t)
        boot.append((m["f1"], m["recall"], m["precision"], m["fpr"]))
    lo, hi = np.percentile(np.array(boot), [2.5, 97.5], axis=0)
    out["ci"] = {k: [float(a), float(b)] for k, a, b in zip(("f1", "recall", "precision", "fpr"), lo, hi)}
    return out


# ------------------------------------------------------------------------------------------- application
def schema() -> str:
    return hashlib.sha256(json.dumps(FEATURES).encode()).hexdigest()[:16]


@lru_cache(maxsize=1)
def registry() -> dict:
    return json.loads(REGISTRY.read_text(encoding="utf-8")) if REGISTRY.exists() else {}


@lru_cache(maxsize=12)
def load(key: str):
    reg = registry()
    if key not in reg.get("models", {}):
        raise ValueError(f"Modèle « {key} » inconnu. Disponibles : {', '.join(reg.get('models', {})) or 'aucun (python -m src.real.train)'}.")
    if reg["schema"] != schema():
        raise RuntimeError("Les modèles « trafic réel » ne correspondent plus au code : relancez python -m src.real.train.")
    return joblib.load(DIR / reg["models"][key]["file"])


def predict(df: pd.DataFrame, key: str | None = None, mode: str = "balanced") -> tuple[np.ndarray, float, str]:
    """(scores, seuil, modèle) pour des conversations de ``pcap_to_sessions``."""
    key = key or registry().get("best")
    m = load(key)
    return m.predict_proba(df[FEATURES].to_numpy(float))[:, 1], float(registry()["models"][key]["thresholds"][mode]), key
