"""Tests des audits de robustesse (src/run_robustness.py) et du test de Brown-Forsythe.

Les sorties CSV sont redirigées vers un dossier temporaire : les vrais résultats de reports/ ne sont
jamais écrasés. Avec les modèles jouets (tests/toy_models.py), ces tests tournent aussi en CI.
"""
import numpy as np
import pandas as pd
import pytest

from src import config as C

needs_models = pytest.mark.skipif(not C.REGISTRY_FILE.exists() or not C.TEST_FILE.exists(),
                                  reason="modèles ou données absents")


@pytest.fixture
def metrics_tmp(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "METRICS_DIR", tmp_path)
    return tmp_path


# ------------------------------------------------------------------ Brown-Forsythe
def test_brown_forsythe_detects_unequal_variances():
    from src.evaluation import statistical_tests as ST
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 400),
                       "same": rng.normal(0, 1, 1200),
                       "diff": np.concatenate([rng.normal(0, 1, 400), rng.normal(0, 1, 400), rng.normal(0, 8, 400)])})
    out = ST.brown_forsythe(df, ["same", "diff"], group="g", n_per_group=None).set_index("feature")
    assert bool(out.loc["diff", "equal_variances_rejected"]) is True
    assert bool(out.loc["same", "equal_variances_rejected"]) is False
    assert out.loc["diff", "sd_ratio_max_min"] > 5


def test_brown_forsythe_skips_constant_columns():
    from src.evaluation import statistical_tests as ST
    df = pd.DataFrame({"g": ["a", "b"] * 50, "const": 1.0, "x": np.arange(100.0)})
    out = ST.brown_forsythe(df, ["const", "x"], group="g", n_per_group=None)
    assert out["feature"].tolist() == ["x"]


# ------------------------------------------------------------------ empreinte / CV par groupe
@pytest.mark.skipif(not C.TRAIN_FILE.exists(), reason="données absentes")
def test_feature_hash_ignores_identifiers_and_labels():
    from src.run_robustness import feature_hash
    row = pd.read_csv(C.TRAIN_FILE, nrows=1)
    twin = row.copy()
    for c in ("srcip", "sport", "dstip", "dsport", "stime", "ltime"):
        if c in twin:
            twin[c] = 0
    twin[C.TARGET_MULTI], twin[C.TARGET_BINARY] = "Worms", 1
    other = row.copy()
    other["sbytes"] = float(other["sbytes"].iloc[0]) + 1
    h = feature_hash(pd.concat([row, twin, other], ignore_index=True))
    assert h[0] == h[1] and h[0] != h[2]


@pytest.mark.skipif(not C.TRAIN_FILE.exists(), reason="données absentes")
def test_group_cv_never_shares_a_vector_between_folds():
    from sklearn.model_selection import StratifiedGroupKFold
    from src.run_robustness import _per_class_sample, feature_hash
    df = _per_class_sample(pd.read_csv(C.TRAIN_FILE, low_memory=False), 300)
    df = pd.concat([df, df.head(200)], ignore_index=True)        # crée des vecteurs répétés
    groups = feature_hash(df)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, va in cv.split(df, df[C.TARGET_MULTI], groups):
        assert not np.isin(groups[va], groups[tr]).any()


# ------------------------------------------------------------------ audits sur les modèles
@needs_models
def test_threshold_scan_is_monotonic(metrics_tmp):
    from src import run_robustness as RR
    test = pd.read_csv(C.TEST_FILE, low_memory=False).sample(1500, random_state=0)
    out = RR.threshold_scan(test)
    rows = pd.DataFrame(out["rows"])
    assert rows["recall"].is_monotonic_decreasing and rows["fpr"].is_monotonic_decreasing
    assert out["deployed_threshold"] == 0.5 and 0.05 <= out["best_threshold"] <= 0.95
    assert (metrics_tmp / "threshold_scan_binary.csv").exists()


@needs_models
def test_latency_measures_every_model(metrics_tmp):
    from src import run_robustness as RR
    test = pd.read_csv(C.TEST_FILE, low_memory=False)
    out = RR.latency(test, n=200, repeats=1)
    reg = RR._registry()
    n_files = sum((C.ALL_MODELS_DIR / m["file"]).exists()
                  for tasks in reg["models"].values() for ms in tasks.values() for m in ms.values())
    assert len(out["rows"]) == n_files > 0
    assert all(r["ms_per_1000_flows"] > 0 and r["size_mb"] > 0 for r in out["rows"])


@needs_models
def test_leakage_audit_quick(metrics_tmp):
    from src import run_robustness as RR
    train = pd.read_csv(C.TRAIN_FILE, low_memory=False)
    test = pd.read_csv(C.TEST_FILE, low_memory=False)
    out = RR.leakage_audit(train, test, quick=True)
    sm = out["summary"]
    assert sm["cv_val_pct_seen_group"] == 0.0
    assert sm["train_unique_vectors"] <= sm["train_rows"]
    assert len(out["group_cv"]) == 2 * len(RR.AUDIT_MODELS)
    for g in out["group_cv"]:
        assert 0 <= g["cv_group_mean"] <= 1 and abs(g["delta"] - (g["cv_group_mean"] - g["cv_standard_mean"])) < 1e-9


@needs_models
def test_rare_class_weighting_quick(metrics_tmp):
    from src import run_robustness as RR
    train = pd.read_csv(C.TRAIN_FILE, low_memory=False)
    test = pd.read_csv(C.TEST_FILE, low_memory=False).sample(3000, random_state=0)
    out = RR.rare_classes(train, test, quick=True)
    df = pd.DataFrame(out["rows"])
    assert set(df["weighting"]) == {"aucune", "équilibrée"} and len(df) == 8
    for c in RR.RARE_CLASSES:
        assert df[f"recall_{c}"].between(0, 1).all()


# ------------------------------------------------------------------ application
@needs_models
def test_robustness_page_and_api():
    from src.app import create_app
    c = create_app().test_client()
    page = c.get("/robustness")
    assert page.status_code == 200 and "Robustesse".encode() in page.data
    assert b'href="/robustness"' in c.get("/").data
    r = c.get("/api/robustness")
    assert r.status_code == 200 and isinstance(r.get_json(), dict)
