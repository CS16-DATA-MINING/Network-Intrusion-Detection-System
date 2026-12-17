"""Tests de la prédiction : modèles déployés, cohérence des sorties, CLI sur PCAP."""
import json

import pandas as pd
import pytest

from src import config as C

pytestmark = pytest.mark.skipif(not (C.BINARY_MODEL_DIR / "pipeline.joblib").exists() or not C.TEST_FILE.exists(),
                                reason="exécuter d'abord le notebook 03 (ou scripts/train.py)")


def test_deployed_metadata_consistent():
    for d, n_cls in ((C.BINARY_MODEL_DIR, 2), (C.MULTI_MODEL_DIR, 10)):
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        assert meta["features"] == C.FEATURES
        assert len(meta["classes"]) == n_cls
        assert meta["cv_score"] > 0.5


def test_predict_flows_on_labelled_test_rows():
    from src.models import predict_flows
    test = pd.read_csv(C.TEST_FILE, low_memory=False).sample(1500, random_state=0)
    out = predict_flows(test)
    assert (out["prediction"] == test["label"].to_numpy()).mean() > 0.95
    assert {"proba_attaque", "categorie_predite", "confiance_categorie"} <= set(out.columns)
    assert out["proba_attaque"].between(0, 1).all()
    # cohérence : normal <=> catégorie « Normal »
    assert ((out["prediction"] == 0) == (out["categorie_predite"] == "Normal")).all()


def test_threshold_monotonic():
    from src.models import predict_flows
    test = pd.read_csv(C.TEST_FILE, low_memory=False).sample(500, random_state=1)
    low = predict_flows(test, threshold=0.2)["prediction"].sum()
    high = predict_flows(test, threshold=0.8)["prediction"].sum()
    assert low >= high


def test_missing_feature_raises():
    from src.models import predict_flows
    test = pd.read_csv(C.TEST_FILE, low_memory=False).head(3).drop(columns=["sbytes"])
    with pytest.raises(ValueError, match="sbytes"):
        predict_flows(test)


def test_cli_on_demo_pcap(tmp_path):
    from src.predict import main
    out_csv = tmp_path / "pred.csv"
    out = main([str(C.SAMPLE_PCAP_DIR / "demo_unsw_testbed.pcap"), "-o", str(out_csv)])
    assert out_csv.exists() and len(out) > 100
    assert out["prediction"].sum() > 0
    df = pd.read_csv(out_csv)
    assert set(C.FEATURES) <= set(df.columns)


def test_portable_profile_without_ttl():
    from src.models import predict_flows
    test = pd.read_csv(C.TEST_FILE, low_memory=False).sample(800, random_state=2)
    out = predict_flows(test, profile="portable")
    assert (out["prediction"] == test["label"].to_numpy()).mean() > 0.9


def test_multiclass_model_returns_attack_type():
    """Chaque flux en alerte reçoit un type d'attaque (jamais « Normal »)."""
    from src.models import load_deployed, predict_flows, predict_proba_frame
    model, meta = load_deployed("multiclass")
    assert meta["classes"] == C.ATTACK_CATEGORIES
    test = pd.read_csv(C.TEST_FILE, low_memory=False).sample(3000, random_state=3)
    proba, classes = predict_proba_frame(test, "multiclass")
    assert proba.shape == (len(test), 10) and abs(proba.sum(axis=1) - 1).max() < 1e-6
    out = predict_flows(test)
    alerts = out[out["prediction"] == 1]
    assert len(alerts) > 0
    assert alerts["categorie_predite"].isin(C.ATTACK_CATEGORIES[1:]).all()
    assert out["confiance_categorie"].between(0, 1).all()
    # le type d'attaque le plus probable est fourni pour tous les flux (changement de seuil)
    assert out["categorie_attaque"].isin(C.ATTACK_CATEGORIES[1:]).all()
    assert out["proba_categorie_attaque"].between(0, 1).all()
    # les catégories prédites sont variées et majoritairement justes
    assert out["categorie_predite"].nunique() >= 7
    true_att = test["label"].to_numpy() == 1
    acc_cat = (out["categorie_predite"].to_numpy()[true_att] == test["attack_cat"].to_numpy()[true_att]).mean()
    assert acc_cat > 0.6


def test_every_category_is_recognised_somewhere():
    """Le classifieur multi-classe reconnaît chaque famille d'attaque au moins une fois."""
    from src.models import predict_flows
    test = pd.read_csv(C.TEST_FILE, low_memory=False)
    sample = pd.concat([g.sample(min(len(g), 150), random_state=0) for _, g in test.groupby("attack_cat")])
    out = predict_flows(sample)
    hits = {c: int(((out["categorie_predite"] == c) & (sample["attack_cat"] == c)).sum()) for c in C.ATTACK_CATEGORIES}
    assert all(v > 0 for v in hits.values()), hits


def test_model_missing_from_profile_gives_clear_error():
    """AdaBoost n'existe qu'en profil complet : en portable, erreur lisible (pas un KeyError brut)."""
    import pandas as pd
    import pytest
    from src import config as C
    from src.models import load_registry, predict_flows
    reg = load_registry()
    missing = [k for k in reg["models"]["full"]["binary"] if k not in reg["models"]["portable"]["binary"]]
    if not missing:
        pytest.skip("tous les modèles existent dans les deux profils")
    df = pd.read_csv(C.PROCESSED_DIR / "test.csv", nrows=5)
    with pytest.raises(ValueError, match="Modèles disponibles"):
        predict_flows(df, model_key=missing[0], profile="portable")
