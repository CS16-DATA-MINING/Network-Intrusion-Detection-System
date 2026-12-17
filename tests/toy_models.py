"""Modèles « jouets » pour les tests (jamais utilisés par l'application réelle).

Les vrais modèles (models/, ~200 Mo, ~3 h d'entraînement) ne sont pas toujours présents : dépôt
fraîchement cloné, intégration continue. Sans eux, presque tous les tests seraient ignorés.
Ce module construit en quelques secondes un dossier ``models/`` complet et au même format
(``all/registry.json``, ``all/*.joblib``, ``binaire/`` et ``multiclasse/`` avec ``metadata.json``)
à partir d'un petit échantillon de ``data/processed/train.csv`` : 3 modèles simples (Zero-R,
arbre de décision peu profond, Naïve Bayes gaussien) pour les deux tâches et les deux profils.

Utilisation automatique : ``tests/conftest.py`` l'appelle si ``models/all/registry.json`` est absent
(ou si ``NIDS_TOY_MODELS=1``), dans un dossier temporaire désigné par ``NIDS_MODELS_DIR``.
Utilisation manuelle : ``python tests/toy_models.py <dossier>``.
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

# mêmes clés que les vrais modèles (les tests en désignent certains), en version très réduite
TOY_PARAMS = {"zero_r": {}, "knn": {"n_neighbors": 5}, "decision_tree": {"max_depth": 8},
              "random_forest": {"n_estimators": 20, "max_depth": 8, "n_jobs": 1},
              "gaussian_nb": {}, "bernoulli_nb": {}, "multinomial_nb": {},
              "logistic_regression": {"max_iter": 300},
              "extra_trees": {"n_estimators": 20, "max_depth": 8, "n_jobs": 1},
              "hist_gb": {"max_iter": 30}, "xgboost": {"n_estimators": 30, "max_depth": 4, "n_jobs": 1}}
TOY_KEYS = tuple(TOY_PARAMS)
BEST = "decision_tree"


def _sample(df, col, frac, seed):
    """Échantillon stratifié proportionnel (garde l'équilibre réel normal / attaques, et chaque catégorie)."""
    return df.groupby(col).sample(frac=frac, random_state=seed).reset_index(drop=True)


def build(dest: Path, frac: float = 0.08) -> Path:
    """Écrit un dossier models/ jouet dans ``dest`` et renvoie ``dest``."""
    import joblib
    import pandas as pd
    import sklearn
    import numpy as np

    from src import config as C
    from src.integrity import schema_hash
    from src.evaluate import binary_metrics, multiclass_metrics, scores_of
    from src.models import make_pipeline, model_specs
    from src.preprocessing import feature_frame

    dest = Path(dest)
    all_dir, bin_dir, multi_dir = dest / "all", dest / "binaire", dest / "multiclasse"
    for d in (all_dir, bin_dir, multi_dir):
        d.mkdir(parents=True, exist_ok=True)
    train = _sample(pd.read_csv(C.TRAIN_FILE, low_memory=False), C.TARGET_MULTI, frac, 0)
    test = _sample(pd.read_csv(C.TEST_FILE, low_memory=False), C.TARGET_MULTI, frac, 1)
    cat_idx = {c: i for i, c in enumerate(C.ATTACK_CATEGORIES)}
    specs = {s.key: s for s in model_specs()}
    reg = {"toy": True, "schema_hash": schema_hash(), "class_names": list(C.ATTACK_CATEGORIES), "features": C.FEATURES, "ttl_features": C.TTL_FEATURES,
           "models": {}, "best": {}, "metrics": {}, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "time_s": {}, "versions": {"sklearn": sklearn.__version__, "pandas": pd.__version__,
                                      "numpy": np.__version__},
           "train_rows": int(len(train)), "test_rows": int(len(test))}
    Xtr, Xte = feature_frame(train), feature_frame(test)
    for profile in ("full", "portable"):
        drop = C.TTL_FEATURES if profile == "portable" else ()
        reg["best"][profile] = {}
        for task in ("binary", "multiclass"):
            if task == "binary":
                ytr, yte = train[C.TARGET_BINARY].to_numpy(), test[C.TARGET_BINARY].to_numpy()
            else:
                ytr = train[C.TARGET_MULTI].map(cat_idx).to_numpy()
                yte = test[C.TARGET_MULTI].map(cat_idx).to_numpy()
            rows = []
            for key in TOY_KEYS:
                spec = specs[key]
                pipe = make_pipeline(spec, drop=drop)
                params = dict(TOY_PARAMS[key])
                if key == "xgboost" and task == "multiclass":
                    params["eval_metric"] = "mlogloss"
                pipe.set_params(**{f"clf__{k}": v for k, v in params.items()})
                t0 = time.time()
                pipe.fit(Xtr, ytr)
                fit_s = time.time() - t0
                pred, sc = pipe.predict(Xte), scores_of(pipe, Xte)
                if task == "binary":
                    m = binary_metrics(yte, pred, None if sc is None else sc[:, 1])
                    main = m["f1"]
                else:
                    m = multiclass_metrics(yte, pred, sc, list(C.ATTACK_CATEGORIES))
                    main = m["f1_macro"]
                fname = f"{task}_{profile}_{key}.joblib"
                joblib.dump(pipe, all_dir / fname)
                reg["models"].setdefault(profile, {}).setdefault(task, {})[key] = {
                    "file": fname, "name": spec.name, "family": spec.family, "params": params}
                rows.append({"key": key, "model": spec.name, "family": spec.family,
                             "cv_mean": main, "cv_std": 0.0, "cv_common_mean": main, "cv_common_std": 0.0,
                             "test_main": main, "n_configs": 1, "search_time_s": 0.0, "fit_time_s": fit_s,
                             "predict_time_ms_per_1k": 0.0, "n_train_fit": int(len(train)),
                             "best_params": json.dumps(params), "note": "modèle jouet (tests uniquement)", **m})
            reg["metrics"].setdefault(profile, {})[task] = rows
            reg["best"][profile][task] = BEST
    (all_dir / "registry.json").write_text(json.dumps(reg, ensure_ascii=False), encoding="utf-8")
    for task, d in (("binary", bin_dir), ("multiclass", multi_dir)):
        entry = reg["models"]["full"][task][BEST]
        row = next(r for r in reg["metrics"]["full"][task] if r["key"] == BEST)
        shutil.copyfile(all_dir / entry["file"], d / "pipeline.joblib")
        meta = {"task": task, "model_key": BEST, "model_name": entry["name"], "profile": "full",
                "schema_hash": schema_hash(), "features": C.FEATURES, "categorical": C.CATEGORICAL_FEATURES,
                "classes": ["Normal", "Attaque"] if task == "binary" else list(C.ATTACK_CATEGORIES),
                "hyperparameters": entry["params"], "default_threshold": 0.5 if task == "binary" else None,
                "cv_score": row["cv_mean"], "cv_std": 0.0, "cv_search_score": row["cv_mean"],
                "test_metrics": {k: v for k, v in row.items() if isinstance(v, (int, float))},
                "train_rows": reg["train_rows"], "test_rows": reg["test_rows"],
                "selection": "modèle jouet (tests uniquement)", "versions": reg["versions"], "toy": True}
        (d / "metadata.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return dest


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    out = build(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("toy_models"))
    print(f"Modèles jouets écrits dans {out}")
