"""Audits de robustesse du protocole d'évaluation (complète ``src.run_analysis``).

Quatorze analyses, toutes sur les fichiers déjà produits (train/test, modèles entraînés) :

1. Brown-Forsythe : égalité des variances entre catégories (2e hypothèse de l'ANOVA).
2. Balayage du seuil de décision du modèle binaire déployé (précision / rappel / F1 / FPR).
3. Latence de prédiction de chaque modèle comparé (ms pour 1 000 flux) et taille du fichier.
4. Audit de fuite : vecteurs de features répétés, et validation croisée « par groupe »
   (StratifiedGroupKFold, groupe = empreinte des 39 features) comparée à la CV standard :
   un même vecteur ne peut plus être à la fois dans les plis d'entraînement et de validation.
   C'est un AUDIT : les modèles déployés et leur sélection (CV standard) ne changent pas.
5. Classes rares : effet de la pondération des classes (class_weight / sample_weight)
   sur le rappel de Worms, Shellcode, Backdoor et Analysis.
6. Calibration : les probabilités du modèle binaire déployé sont-elles fiables ? (courbe, Brier, ECE).
7. Bruit : perte de F1 quand les features numériques du test sont perturbées de 1, 5 et 10 %.
8. Dérive train/test : indice PSI de chaque feature.
9 à 14 : voir ``src/robustness_extra.py`` (seuil en validation croisée, calibration de tous les modèles,
   quasi-doublons, sous-groupes, détecteur à règles, classifieur hiérarchique et rejet).

Usage : ``python -m src.run_robustness``          (reprend les sections déjà calculées)
        ``python -m src.run_robustness --fresh``  (recalcule tout)
        ``python -m src.run_robustness --quick``  (sous-échantillon : vérification rapide)
Sortie : reports/metrics/robustness.json + tableaux CSV (préfixe indiqué dans chaque fonction).
Parallélisme : variable NIDS_JOBS (défaut 2, comme l'entraînement).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import brier_score_loss, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, cross_val_score
from sklearn.utils.class_weight import compute_sample_weight

from src import config as C
from src.evaluation import statistical_tests as ST
from src.models import make_pipeline, model_specs
from src.preprocessing import feature_frame

warnings.filterwarnings("ignore")
RS = C.RANDOM_STATE
N_JOBS = int(os.environ.get("NIDS_JOBS", "2"))
OUT_FILE = C.METRICS_DIR / "robustness.json"
RARE_CLASSES = ["Worms", "Shellcode", "Backdoor", "Analysis"]
AUDIT_MODELS = ["decision_tree", "random_forest", "xgboost"]
NOISE_LEVELS = [0.01, 0.05, 0.10]
BINARY_FLAGS = ["is_sm_ips_ports", "is_ftp_login"]      # indicateurs 0/1 : un bruit relatif n'a pas de sens
PSI_EPS = 1e-4                                          # évite log(0) pour une classe vide


def _registry() -> dict:
    return json.loads(C.REGISTRY_FILE.read_text(encoding="utf-8"))


def _y_multi(df: pd.DataFrame) -> np.ndarray:
    return df[C.TARGET_MULTI].map({c: i for i, c in enumerate(C.ATTACK_CATEGORIES)}).to_numpy()


def _per_class_sample(df: pd.DataFrame, n: int = 600) -> pd.DataFrame:
    """Au plus n lignes par catégorie (mode --quick)."""
    return df.sample(frac=1, random_state=RS).groupby(C.TARGET_MULTI).head(n)


def feature_hash(df: pd.DataFrame) -> np.ndarray:
    """Empreinte d'un flux = hachage de ses 39 features (identifiants exclus)."""
    return pd.util.hash_pandas_object(feature_frame(df), index=False).to_numpy()


def tuned_pipeline(task: str, key: str, reg: dict, **overrides):
    """Pipeline non ajusté avec les hyperparamètres retenus par l'entraînement (registry)."""
    spec = next(s for s in model_specs() if s.key == key)
    pipe = make_pipeline(spec)
    params = {f"clf__{k}": v for k, v in reg["models"]["full"][task][key]["params"].items()}
    params.update({f"clf__{k}": v for k, v in overrides.items()})
    if "n_jobs" in pipe.named_steps["clf"].get_params() and key != "logistic_regression":
        params["clf__n_jobs"] = N_JOBS          # (sans effet sur LogisticRegression depuis sklearn 1.8)
    if key == "xgboost" and task == "multiclass":
        params["clf__eval_metric"] = "mlogloss"
    return pipe.set_params(**params)


# --------------------------------------------------------------------------- 1
def brown_forsythe(train: pd.DataFrame) -> dict:
    """Sortie : stat_brown_forsythe.csv (10 catégories) et stat_brown_forsythe_label.csv (normal/attaque)."""
    cat = ST.brown_forsythe(train, C.NUMERIC_FEATURES, group=C.TARGET_MULTI)
    lab = ST.brown_forsythe(train, C.NUMERIC_FEATURES, group=C.TARGET_BINARY)
    cat.to_csv(C.METRICS_DIR / "stat_brown_forsythe.csv", index=False)
    lab.to_csv(C.METRICS_DIR / "stat_brown_forsythe_label.csv", index=False)
    print(f"  catégories : {int(cat['equal_variances_rejected'].sum())}/{len(cat)} rejets ; "
          f"normal/attaque : {int(lab['equal_variances_rejected'].sum())}/{len(lab)}")
    return {"by_category": cat.to_dict(orient="records"), "by_label": lab.to_dict(orient="records"),
            "n_tests": int(len(cat)), "n_rejected_category": int(cat["equal_variances_rejected"].sum()),
            "n_rejected_label": int(lab["equal_variances_rejected"].sum()),
            "n_per_group": 5000}


# --------------------------------------------------------------------------- 2
def threshold_scan(test: pd.DataFrame) -> dict:
    """Sortie : threshold_scan_binary.csv. Descriptif : le seuil déployé reste 0,5 (choisir le
    seuil sur le jeu de test serait une fuite ; il faudrait le choisir en validation croisée)."""
    reg = _registry()
    pipe = joblib.load(C.BINARY_MODEL_DIR / "pipeline.joblib")
    X, y = feature_frame(test), test[C.TARGET_BINARY].to_numpy()
    proba = pipe.predict_proba(X)[:, 1]
    rows = []
    for t in np.round(np.arange(0.05, 0.951, 0.05), 2):
        pred = (proba >= t).astype(int)
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        rows.append({"threshold": float(t),
                     "precision": float(precision_score(y, pred, zero_division=0)),
                     "recall": float(recall_score(y, pred, zero_division=0)),
                     "f1": float(f1_score(y, pred, zero_division=0)),
                     "fpr": fp / max(int((y == 0).sum()), 1), "false_positives": fp, "false_negatives": fn})
    df = pd.DataFrame(rows)
    df.to_csv(C.METRICS_DIR / "threshold_scan_binary.csv", index=False)
    best = df.loc[df["f1"].idxmax()]
    print(f"  seuil 0,5 : F1={df.loc[df['threshold'] == 0.5, 'f1'].iloc[0]:.4f} ; "
          f"max F1={best['f1']:.4f} à {best['threshold']:.2f}")
    return {"model": reg["best"]["full"]["binary"], "rows": rows,
            "best_threshold": float(best["threshold"]), "best_f1": float(best["f1"]),
            "deployed_threshold": 0.5}


# --------------------------------------------------------------------------- 3
def latency(test: pd.DataFrame, n: int = 1000, repeats: int = 3) -> dict:
    """Sortie : prediction_latency.csv (médiane de `repeats` mesures, après un appel d'échauffement)."""
    reg = _registry()
    X = feature_frame(test.sample(n, random_state=RS))
    rows = []
    for profile, tasks in reg["models"].items():
        for task, models in tasks.items():
            for key, m in models.items():
                path = C.ALL_MODELS_DIR / m["file"]
                if not path.exists():
                    continue
                t0 = time.perf_counter()
                pipe = joblib.load(path)
                load_s = time.perf_counter() - t0
                pipe.predict_proba(X.iloc[:10])
                times = []
                for _ in range(repeats):
                    t0 = time.perf_counter()
                    pipe.predict_proba(X)
                    times.append(time.perf_counter() - t0)
                ms = 1000 * float(np.median(times)) * 1000 / n
                rows.append({"profile": profile, "task": task, "key": key, "name": m["name"],
                             "ms_per_1000_flows": ms, "load_s": load_s,
                             "size_mb": path.stat().st_size / 1e6})
                print(f"  {profile:<8} {task:<10} {m['name']:<34} {ms:9.1f} ms / 1 000 flux")
                del pipe
    df = pd.DataFrame(rows).sort_values(["profile", "task", "ms_per_1000_flows"])
    df.to_csv(C.METRICS_DIR / "prediction_latency.csv", index=False)
    return {"rows": df.to_dict(orient="records"), "n_flows": n, "repeats": repeats}


# --------------------------------------------------------------------------- 4
def leakage_audit(train: pd.DataFrame, test: pd.DataFrame, quick: bool = False) -> dict:
    """Sortie : strict_group_cv.csv (CV standard vs CV par groupe, mêmes hyperparamètres)."""
    reg = _registry()
    h_tr, h_te = feature_hash(train), feature_hash(test)
    counts = pd.Series(h_tr).value_counts()
    n_lab = pd.DataFrame({"h": h_tr, "y": train[C.TARGET_MULTI].to_numpy()}).groupby("h")["y"].nunique()
    seen = np.isin(h_te, h_tr)
    summary = {"train_rows": int(len(train)), "train_unique_vectors": int(len(counts)),
               "train_rows_in_repeated_vectors": int(counts[counts > 1].sum()),
               "train_repeated_vector_groups": int((counts > 1).sum()),
               "train_conflicting_groups": int((n_lab > 1).sum()),
               "test_rows": int(len(test)), "test_rows_seen_in_train": int(seen.sum()),
               "test_pct_seen_in_train": float(seen.mean())}

    data = train
    if quick:
        data = _per_class_sample(train)
    X, groups = feature_frame(data), feature_hash(data)
    std_cv = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=RS)
    grp_cv = StratifiedGroupKFold(n_splits=C.CV_FOLDS, shuffle=True, random_state=RS)

    # part des lignes de validation dont le vecteur existe dans les plis d'entraînement (CV standard)
    y_cat = data[C.TARGET_MULTI].to_numpy()
    seen_std = [np.isin(groups[va], groups[tr]).mean() for tr, va in std_cv.split(X, y_cat)]
    seen_grp = [np.isin(groups[va], groups[tr]).mean() for tr, va in grp_cv.split(X, y_cat, groups)]
    summary["cv_val_pct_seen_standard"] = float(np.mean(seen_std))
    summary["cv_val_pct_seen_group"] = float(np.mean(seen_grp))

    rows = []
    for task, y, scoring in (("binary", data[C.TARGET_BINARY].to_numpy(), "f1"),
                             ("multiclass", _y_multi(data), "f1_macro")):
        for key in AUDIT_MODELS:
            pipe = tuned_pipeline(task, key, reg)
            t0 = time.time()
            s_std = cross_val_score(clone(pipe), X, y, cv=std_cv, scoring=scoring, n_jobs=1)
            s_grp = cross_val_score(clone(pipe), X, y, cv=grp_cv, groups=groups, scoring=scoring, n_jobs=1)
            rows.append({"task": task, "key": key, "name": reg["models"]["full"][task][key]["name"],
                         "metric": scoring, "cv_standard_mean": float(s_std.mean()),
                         "cv_standard_std": float(s_std.std()), "cv_group_mean": float(s_grp.mean()),
                         "cv_group_std": float(s_grp.std()), "delta": float(s_grp.mean() - s_std.mean()),
                         "folds_standard": s_std.round(5).tolist(), "folds_group": s_grp.round(5).tolist()})
            print(f"  {task:<10} {key:<14} standard={s_std.mean():.4f}  groupe={s_grp.mean():.4f}  "
                  f"Δ={s_grp.mean() - s_std.mean():+.4f}  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.drop(columns=["folds_standard", "folds_group"]).to_csv(C.METRICS_DIR / "strict_group_cv.csv", index=False)
    return {"summary": summary, "group_cv": rows, "quick": quick, "cv_rows": int(len(data))}


# --------------------------------------------------------------------------- 5
def rare_classes(train: pd.DataFrame, test: pd.DataFrame, quick: bool = False) -> dict:
    """Sortie : rare_class_weights.csv (multi-classe ; ajusté sur train, évalué sur test)."""
    reg = _registry()
    if quick:
        train = _per_class_sample(train)
    Xtr, ytr = feature_frame(train), _y_multi(train)
    Xte, yte = feature_frame(test), _y_multi(test)
    idx = {c: i for i, c in enumerate(C.ATTACK_CATEGORIES)}
    rows = []
    for key in ("decision_tree", "random_forest", "logistic_regression", "xgboost"):
        for weighting in ("aucune", "équilibrée"):
            fit_kw = {}
            if key == "xgboost":
                pipe = tuned_pipeline("multiclass", key, reg)
                if weighting == "équilibrée":
                    fit_kw["clf__sample_weight"] = compute_sample_weight("balanced", ytr)
            else:
                pipe = tuned_pipeline("multiclass", key, reg,
                                      class_weight=None if weighting == "aucune" else "balanced")
            t0 = time.time()
            pipe.fit(Xtr, ytr, **fit_kw)
            pred = pipe.predict(Xte)
            rec = recall_score(yte, pred, labels=list(range(len(C.ATTACK_CATEGORIES))), average=None,
                               zero_division=0)
            r = {"key": key, "name": reg["models"]["full"]["multiclass"][key]["name"], "weighting": weighting,
                 "f1_macro": float(f1_score(yte, pred, average="macro")),
                 "accuracy": float((pred == yte).mean())}
            r.update({f"recall_{c}": float(rec[idx[c]]) for c in RARE_CLASSES})
            r["recall_rare_mean"] = float(np.mean([r[f"recall_{c}"] for c in RARE_CLASSES]))
            rows.append(r)
            print(f"  {key:<20} {weighting:<11} F1-macro={r['f1_macro']:.4f}  "
                  f"rappel rares={r['recall_rare_mean']:.3f}  ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    df.to_csv(C.METRICS_DIR / "rare_class_weights.csv", index=False)
    support = {c: int((test[C.TARGET_MULTI] == c).sum()) for c in RARE_CLASSES}
    return {"rows": rows, "rare_classes": RARE_CLASSES, "test_support": support, "quick": quick}


# --------------------------------------------------------------------------- 6
def calibration_table(y: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> tuple[pd.DataFrame, float]:
    """Courbe de fiabilité (intervalles égaux) et ECE = écart moyen |observé - prédit| pondéré par l'effectif."""
    y, proba = np.asarray(y), np.asarray(proba)
    idx = np.minimum((proba * n_bins).astype(int), n_bins - 1)
    rows = []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            rows.append({"bin_low": b / n_bins, "bin_high": (b + 1) / n_bins, "n": int(m.sum()),
                         "mean_predicted": float(proba[m].mean()), "observed_rate": float(y[m].mean())})
    df = pd.DataFrame(rows)
    ece = float(((df["observed_rate"] - df["mean_predicted"]).abs() * df["n"]).sum() / len(y))
    return df, ece


def calibration(test: pd.DataFrame) -> dict:
    """Sortie : calibration_binary.csv. Référence du Brier : prédire toujours la proportion d'attaques."""
    pipe = joblib.load(C.BINARY_MODEL_DIR / "pipeline.joblib")
    y = test[C.TARGET_BINARY].to_numpy()
    proba = pipe.predict_proba(feature_frame(test))[:, 1]
    df, ece = calibration_table(y, proba)
    df.to_csv(C.METRICS_DIR / "calibration_binary.csv", index=False)
    brier, prev = float(brier_score_loss(y, proba)), float(y.mean())
    ref = prev * (1 - prev)
    high = proba >= 0.95
    out = {"model": _registry()["best"]["full"]["binary"], "rows": df.to_dict(orient="records"), "n": int(len(y)),
           "brier": brier, "brier_reference": ref, "brier_skill": 1 - brier / ref if ref else None, "ece": ece,
           "prevalence": prev, "n_above_95": int(high.sum()),
           "observed_above_95": float(y[high].mean()) if high.any() else None}
    print(f"  Brier={brier:.4f} (référence {ref:.4f}) ; ECE={ece:.4f}")
    return out


# --------------------------------------------------------------------------- 7
def integer_features(df: pd.DataFrame) -> list[str]:
    """Features numériques à valeurs entières (TTL, tailles, compteurs), indicateurs 0/1 exclus."""
    return [c for c in C.NUMERIC_FEATURES if c not in BINARY_FLAGS and (df[c].dropna() % 1 == 0).all()]


def add_noise(df: pd.DataFrame, level: float, rng: np.random.Generator, continuous_only: bool = False) -> pd.DataFrame:
    """Bruit gaussien relatif : x * (1 + level * N(0, 1)), borné à 0 (aucune feature n'est négative).

    Les features entières sont arrondies (un TTL de 253,7 n'existe pas) ou laissées intactes (`continuous_only`).
    Les valeurs nulles restent nulles ; indicateurs 0/1 et variables catégorielles sont inchangés."""
    out = df.copy()
    ints = integer_features(df)
    cols = [c for c in C.NUMERIC_FEATURES if c not in BINARY_FLAGS and not (continuous_only and c in ints)]
    x = out[cols].to_numpy(dtype=float)
    out[cols] = np.clip(x * (1 + level * rng.standard_normal(x.shape)), 0, None)
    if not continuous_only:
        out[ints] = out[ints].round()
    return out


def noise(test: pd.DataFrame, repeats: int = 3) -> dict:
    """Sortie : noise_robustness.csv (moyenne et écart-type de `repeats` tirages). Modèles non ré-entraînés.

    ``drop_continuous`` : perte si seules les features continues sont bruitées (localise la fragilité)."""
    reg = _registry()
    rows = []
    for task, folder in (("binary", C.BINARY_MODEL_DIR), ("multiclass", C.MULTI_MODEL_DIR)):
        best = reg["best"]["full"][task]
        y = test[C.TARGET_BINARY].to_numpy() if task == "binary" else _y_multi(test)
        avg = "binary" if task == "binary" else "macro"
        paths = {best: folder / "pipeline.joblib"}
        rf = reg["models"]["full"][task].get("random_forest")
        if rf and (C.ALL_MODELS_DIR / rf["file"]).exists():
            paths.setdefault("random_forest", C.ALL_MODELS_DIR / rf["file"])      # point de comparaison
        for key, path in paths.items():
            pipe = joblib.load(path)
            base = None
            for level in [0.0, *NOISE_LEVELS]:
                def scores_for(continuous_only: bool, pipe=pipe, y=y, level=level, avg=avg) -> list[float]:
                    return [float(f1_score(y, pipe.predict(feature_frame(
                        add_noise(test, level, np.random.default_rng(RS + r), continuous_only))),
                        average=avg, zero_division=0)) for r in range(repeats if level else 1)]
                scores = scores_for(False)
                mean = float(np.mean(scores))
                base = mean if base is None else base
                rows.append({"task": task, "key": key, "name": reg["models"]["full"][task][key]["name"],
                             "deployed": key == best, "noise": level, "f1_mean": mean,
                             "f1_std": float(np.std(scores)), "drop": base - mean,
                             "drop_continuous": base - float(np.mean(scores_for(True))) if level else 0.0})
                print(f"  {task:<10} {key:<14} bruit {level:>4.0%} : F1={mean:.4f} (perte {100 * (base - mean):+.2f} pts)")
            del pipe
    df = pd.DataFrame(rows)
    df.to_csv(C.METRICS_DIR / "noise_robustness.csv", index=False)
    return {"rows": df.to_dict(orient="records"), "levels": NOISE_LEVELS, "repeats": repeats, "n": int(len(test)),
            "integer_features": integer_features(test)}


# --------------------------------------------------------------------------- 8
def psi(expected: pd.Series, actual: pd.Series, n_bins: int = 10) -> float:
    """Population Stability Index ; classes = déciles de `expected` (numérique) ou modalités (catégoriel)."""
    if pd.api.types.is_numeric_dtype(expected):
        edges = np.unique(np.nanquantile(expected, np.linspace(0, 1, n_bins + 1)[1:-1]))
        # side="left" : la borne appartient à la classe de gauche, la masse en 0 reste donc isolée
        a = np.bincount(np.searchsorted(edges, expected.dropna(), side="left"), minlength=len(edges) + 1)
        b = np.bincount(np.searchsorted(edges, actual.dropna(), side="left"), minlength=len(edges) + 1)
    else:
        e, t = expected.astype(str), actual.astype(str)
        cats = sorted(set(e) | set(t))
        a = e.value_counts().reindex(cats, fill_value=0).to_numpy()
        b = t.value_counts().reindex(cats, fill_value=0).to_numpy()
    p, q = np.maximum(a / a.sum(), PSI_EPS), np.maximum(b / b.sum(), PSI_EPS)
    return float(((q - p) * np.log(q / p)).sum())


def drift(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Sortie : drift_psi.csv. Repères usuels : < 0,1 stable ; 0,1 à 0,25 à surveiller ; > 0,25 dérive."""
    a, b = feature_frame(train), feature_frame(test)
    df = pd.DataFrame([{"feature": c, "psi": psi(a[c], b[c])} for c in C.FEATURES])
    df["level"] = np.select([df["psi"] < 0.1, df["psi"] <= 0.25], ["stable", "à surveiller"], "dérive")
    df = df.sort_values("psi", ascending=False, ignore_index=True)
    df.to_csv(C.METRICS_DIR / "drift_psi.csv", index=False)
    print(f"  PSI max = {df['psi'].iloc[0]:.4f} ({df['feature'].iloc[0]})")
    return {"rows": df.to_dict(orient="records"), "max_psi": float(df["psi"].iloc[0]),
            "n_features": int(len(df)), "n_unstable": int((df["psi"] >= 0.1).sum())}


SECTIONS = ["brown_forsythe", "threshold_scan", "latency", "leakage", "rare_classes", "calibration", "noise", "drift",
            "oof_threshold", "calibration_models", "near_duplicates", "subgroups", "rule_detector", "hierarchical"]


def main(fresh: bool = False, quick: bool = False, only: list[str] | None = None) -> dict:
    from src import robustness_extra as RX
    t0 = time.time()
    train = pd.read_csv(C.TRAIN_FILE, low_memory=False)
    test = pd.read_csv(C.TEST_FILE, low_memory=False)
    out = {}
    if OUT_FILE.exists() and not fresh:
        out = json.loads(OUT_FILE.read_text(encoding="utf-8"))
    steps = {"brown_forsythe": lambda: brown_forsythe(train),
             "threshold_scan": lambda: threshold_scan(test),
             "latency": lambda: latency(test),
             "leakage": lambda: leakage_audit(train, test, quick),
             "rare_classes": lambda: rare_classes(train, test, quick),
             "calibration": lambda: calibration(test),
             "noise": lambda: noise(_per_class_sample(test) if quick else test),
             "drift": lambda: drift(train, test),
             "oof_threshold": lambda: RX.oof_threshold(train, test, _registry(), 5000 if quick else None),
             "calibration_models": lambda: RX.calibration_models(test, _registry()),
             "near_duplicates": lambda: RX.near_duplicates(train, test, _registry()),
             "subgroups": lambda: RX.subgroups(test),
             "rule_detector": lambda: RX.rule_detector(train, test, _registry()),
             "hierarchical": lambda: RX.hierarchical(train, test, _registry(), 5000 if quick else 15000)}
    for i, name in enumerate(SECTIONS, 1):
        if only and name not in only:
            continue
        if name in out and not fresh and not only:
            print(f"{i}) {name} : déjà calculé (reprise)")
            continue
        print(f"{i}) {name}")
        s0 = time.time()
        out[name] = steps[name]()
        out[name]["elapsed_s"] = round(time.time() - s0, 1)
        out["created"] = time.strftime("%Y-%m-%d %H:%M")
        OUT_FILE.write_text(json.dumps(out, default=float, ensure_ascii=False), encoding="utf-8")
    print(f"Terminé en {time.time() - t0:.0f}s -> {OUT_FILE}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Audits de robustesse (seuil, latence, fuite, classes rares, calibration, bruit, dérive)")
    ap.add_argument("--fresh", action="store_true", help="recalcule toutes les sections")
    ap.add_argument("--quick", action="store_true", help="sous-échantillon (vérification rapide)")
    ap.add_argument("--only", nargs="*", choices=SECTIONS, help="sections à (re)calculer")
    a = ap.parse_args()
    main(fresh=a.fresh, quick=a.quick, only=a.only)
