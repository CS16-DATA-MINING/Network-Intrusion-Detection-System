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


# ------------------------------------------------------------------ calibration, bruit, dérive
def test_calibration_table_known_values():
    from src.run_robustness import calibration_table
    df, ece = calibration_table(np.array([0, 0, 1, 1]), np.array([0.0, 0.0, 1.0, 1.0]))
    assert ece == 0 and df["n"].tolist() == [2, 2]
    _, bad = calibration_table(np.array([0, 1] * 50), np.full(100, 0.9))       # annonce 90 %, observe 50 %
    assert bad == pytest.approx(0.4)


def test_psi_detects_shift_and_ignores_identical():
    from src.run_robustness import psi
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0, 1, 5000))
    assert psi(a, a) == 0 and psi(a, pd.Series(rng.normal(0, 1, 5000))) < 0.05
    assert psi(a, a + 2) > 0.25
    assert psi(pd.Series(["tcp", "udp"] * 50), pd.Series(["tcp"] * 95 + ["icmp"] * 5)) > 0.25
    assert psi(pd.Series([0] * 95 + [1] * 5), pd.Series([0] * 50 + [1] * 50)) > 0.25      # variable presque constante


@pytest.mark.skipif(not C.TRAIN_FILE.exists(), reason="données absentes")
def test_noise_keeps_flags_categories_and_zeros():
    from src.run_robustness import BINARY_FLAGS, add_noise
    df = pd.read_csv(C.TRAIN_FILE, nrows=200)
    out = add_noise(df, 0.1, np.random.default_rng(0))
    same = BINARY_FLAGS + C.CATEGORICAL_FEATURES
    pd.testing.assert_frame_equal(out[same], df[same])
    assert (out[C.NUMERIC_FEATURES] >= 0).all().all()
    assert (out["sttl"] % 1 == 0).all()                                  # entiers arrondis
    cont = add_noise(df, 0.1, np.random.default_rng(0), continuous_only=True)
    assert (cont["sttl"] == df["sttl"]).all() and (cont["dur"] != df["dur"]).any()
    assert (out["sbytes"] != df["sbytes"]).any() and (out["dbytes"][df["dbytes"] == 0] == 0).all()


@needs_models
def test_calibration_noise_drift_on_models(metrics_tmp):
    from src import run_robustness as RR
    test = pd.read_csv(C.TEST_FILE, low_memory=False).sample(800, random_state=0)
    cal = RR.calibration(test)
    assert 0 <= cal["brier"] <= 1 and 0 <= cal["ece"] <= 1 and sum(x["n"] for x in cal["rows"]) == 800
    nz = pd.DataFrame(RR.noise(test, repeats=1)["rows"])
    assert set(nz["noise"]) == {0.0, *RR.NOISE_LEVELS} and (nz.loc[nz["noise"] == 0, "drop"] == 0).all()
    dr = RR.drift(pd.read_csv(C.TRAIN_FILE, low_memory=False), test)
    assert len(dr["rows"]) == len(C.FEATURES)
    assert all((metrics_tmp / f).exists() for f in ("calibration_binary.csv", "noise_robustness.csv", "drift_psi.csv"))


# ------------------------------------------------------------------ application
@needs_models
def test_robustness_page_and_api():
    from src.app import create_app
    c = create_app().test_client()
    page = c.get("/robustness")
    assert page.status_code == 200 and b"Robustesse" in page.data
    assert b'href="/robustness"' in c.get("/").data
    r = c.get("/api/robustness")
    assert r.status_code == 200 and isinstance(r.get_json(), dict)
