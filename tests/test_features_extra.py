"""Pages et services ajoutés : qualité des données, prédiction par lot, historique SQLite."""
import io

import pandas as pd
import pytest

from src import config as C

pytestmark = pytest.mark.skipif(not C.REGISTRY_FILE.exists() or not C.TEST_FILE.exists(),
                                reason="lancer d'abord src.prepare_data et src.train")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from src import db as DB
    monkeypatch.setattr(DB, "DB_PATH", tmp_path / "test_history.sqlite")
    from src.app import create_app
    app = create_app()
    app.testing = True
    return app.test_client()


def test_quality_matches_cleaning_report(client):
    q = client.get("/api/quality").get_json()
    rep = q["cleaning"]
    assert q["duplicates"]["extra_copies"] == rep["duplicates_removed"]
    assert q["duplicates"]["distinct_rows"] == rep["rows_out"]
    assert q["conflicts"]["n_rows"] == rep["conflicting_vectors"]
    assert q["overlap"]["same_label"] == 0          # doublons retirés avant le split : pas de fuite
    assert q["p99"] and {"feature", "p99", "max"} <= set(q["p99"][0])


def test_csv_template_has_all_feature_columns(client):
    r = client.get("/api/csv-template")
    cols = r.data.decode().strip().split(",")
    assert r.status_code == 200 and set(C.FEATURES) <= set(cols)
    assert "label" not in cols and "attack_cat" not in cols


def test_batch_csv_with_ground_truth_is_evaluated_and_logged(client):
    df = pd.read_csv(C.TEST_FILE, low_memory=False).sample(250, random_state=3)
    data = {"file": (io.BytesIO(df.to_csv(index=False).encode()), "lot.csv"), "profile": "full"}
    j = client.post("/api/pcap", data=data, content_type="multipart/form-data").get_json()
    assert j["n_flows"] == 250 and j["truth"]["recall"] > 0.9
    assert sum(j["true_counts"].values()) == 250 and j["history_id"] >= 1
    h = client.get("/api/history").get_json()
    assert h["stats"]["analyses"]["n"] == 1 and h["analyses"][0]["kind"] == "csv"


def test_batch_rejects_empty_csv(client):
    data = {"file": (io.BytesIO(b",".join(c.encode() for c in C.FEATURES) + b"\n"), "vide.csv")}
    r = client.post("/api/pcap", data=data, content_type="multipart/form-data")
    assert r.status_code == 400


def test_history_save_list_export_delete(client):
    from src import services as S
    feats = S.presets()[next(iter(S.presets()))]
    r = client.post("/api/history/prediction", json={"features": feats, "note": "essai"}).get_json()
    assert r["id"] == 1
    h = client.get("/api/history").get_json()
    assert h["stats"]["predictions"]["n"] == 1 and h["predictions"][0]["note"] == "essai"
    csv = client.get("/api/history/export/predictions").data.decode()
    assert "essai" in csv.splitlines()[1]
    assert client.delete("/api/history/predictions/1").get_json()["deleted"] == 1
    assert client.get("/api/history").get_json()["stats"]["predictions"]["n"] == 0
    assert client.delete("/api/history/inconnue").status_code == 404


def test_history_save_rejects_invalid_input(client):
    r = client.post("/api/history/prediction", json={"features": {"sbytes": -1}})
    assert r.status_code == 400


def test_validation_curves_and_no_star(client):
    m = client.get("/api/models?task=binary&profile=full").get_json()
    assert [p["value"] for p in m["validation_curves"]["knn"]["n_neighbors"]] == ["1", "3", "5", "9", "15"]
    for url in ("/predict", "/pcap", "/models"):
        assert "★".encode() not in client.get(url).data


def test_light_mode_avoids_heavy_models(monkeypatch):
    from src import models as M
    from src import services as S
    if S.registry().get("toy"):
        pytest.skip("nécessite les vrais modèles lourds (stacking) : absents avec les modèles jouets")
    monkeypatch.setattr(M, "LIGHT", True)
    keys = [m["key"] for m in S.available_models("multiclass", "full")]
    assert "stacking" not in keys and "xgboost" in keys
    feats = S.presets()[next(iter(S.presets()))]
    proba, classes = M.predict_proba_frame(pd.DataFrame([feats]), "multiclass", "stacking", "full")
    assert proba.shape == (1, len(classes))                   # repli automatique sur XGBoost
