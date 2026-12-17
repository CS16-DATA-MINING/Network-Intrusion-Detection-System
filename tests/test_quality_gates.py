"""Tests : schéma des features, API documentée, sécurité, triage, contrefactuel, assistant, métriques de référence."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import config as C

ROOT = Path(__file__).resolve().parents[1]
needs_models = pytest.mark.skipif(not C.REGISTRY_FILE.exists(), reason="modèles non entraînés")


# ------------------------------------------------------------------ schéma et empreintes
def test_schema_guard():
    from src.integrity import SchemaMismatch, check_schema, schema_error, schema_hash
    assert schema_error({"schema_hash": schema_hash(), "features": C.FEATURES}) is None
    assert schema_error({"features": C.FEATURES}) is None                 # ancien artefact sans empreinte
    assert schema_error({"features": C.FEATURES[::-1]})                   # même colonnes, autre ordre
    with pytest.raises(SchemaMismatch):
        check_schema({"schema_hash": "0" * 16})


@needs_models
def test_load_model_refuses_other_schema(monkeypatch):
    from src import models as M
    from src.integrity import SchemaMismatch
    reg = {**M.load_registry(), "schema_hash": "0" * 16}
    monkeypatch.setattr(M, "load_registry", lambda: reg)
    getattr(M.load_model, "cache_clear", lambda: None)()
    with pytest.raises(SchemaMismatch):
        M.load_model("binary", reg["best"]["full"]["binary"], "full")


def test_file_hash_ignores_line_endings(tmp_path):
    from src.integrity import file_hash
    body = "a,b\n" * 300_000                                             # dépasse un bloc de lecture (1 Mo)
    (tmp_path / "lf").write_bytes(body.encode())
    (tmp_path / "crlf").write_bytes(body.replace("\n", "\r\n").encode())
    assert file_hash(tmp_path / "lf") == file_hash(tmp_path / "crlf")
    assert file_hash(tmp_path / "lf", text=False) != file_hash(tmp_path / "crlf", text=False)


@needs_models
def test_artifacts_are_consistent():
    sys.path.insert(0, str(ROOT / "scripts"))
    import verify_artifacts as V
    if V._json(C.REGISTRY_FILE).get("toy") or C.MODELS_DIR != ROOT / "models":
        pytest.skip("modèles jouets")
    errors, _ = V.verify()
    assert errors == []


# ------------------------------------------------------------------ choix du modèle et métriques
def test_select_best_uses_cv_not_test(tmp_path, monkeypatch):
    from src import train as T
    monkeypatch.setattr(C, "METRICS_DIR", tmp_path)
    pd.DataFrame({"a": [.9, .8], "b": [.7, .7], "zero_r": [1., 1.]}).to_csv(tmp_path / "fold_scores_binary_full.csv", index=False)
    reg = {"best": {}, "metrics": {"full": {"binary": [{"key": "a", "f1": .1}, {"key": "b", "f1": .99}]}}}
    assert T.select_best("binary", "full", reg) == "a" == reg["best"]["full"]["binary"]
    assert reg["metrics"]["full"]["binary"][0]["cv_common_mean"] == pytest.approx(.85)


def test_binary_metrics_golden_values():
    from src.evaluate import binary_metrics, confusion
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    p = np.array([0, 0, 0, 1, 1, 1, 1, 0])                               # VN 3, FP 1, VP 3, FN 1
    m = binary_metrics(y, p, np.array([.1, .2, .3, .6, .7, .8, .9, .4]))
    assert (m["accuracy"], m["precision"], m["recall"], m["f1"]) == pytest.approx((.75,) * 4)
    assert m["false_alarm_rate"] == pytest.approx(.25)
    assert m["roc_auc"] == pytest.approx(15 / 16)                        # une seule paire mal classée sur 16
    assert confusion(y, p, 2) == [[3, 1], [1, 3]]


# ------------------------------------------------------------------ triage
def test_precision_recall_at_budget():
    from src.triage import precision_recall_at
    assert precision_recall_at([.9, .8, .1, .7], [1, 0, 1, 1], 2) == (.5, pytest.approx(1 / 3))


def test_priority_orders_by_severity():
    from src.triage import add_priority
    out = add_priority(pd.DataFrame({"proba_attaque": [.9, .9, .1], "categorie_attaque": ["Worms", "Reconnaissance", "Worms"]}), None)
    assert out.priorite[0] > out.priorite[1] > out.priorite[2] and out.score_anomalie.isna().all()


@pytest.mark.skipif(not C.TRAIN_FILE.exists(), reason="données absentes")
def test_drift_levels():
    from src.triage import capture_drift
    test = pd.read_csv(C.TEST_FILE, low_memory=False).sample(400, random_state=0)
    assert capture_drift(test)["level"] == "ok"
    ttl = capture_drift(test.assign(sttl=64, dttl=64))
    assert {"sttl", "dttl"} <= set(ttl["ttl_drift"])
    assert capture_drift(test.assign(sttl=64), "portable")["ttl_drift"] == []
    assert capture_drift(test.head(10))["status"] == "too_few"


# ------------------------------------------------------------------ sécurité et API
def test_rate_limiter():
    from src.security import RateLimiter
    r = RateLimiter(window=60)
    assert [r.retry_after(("ip", "/x"), 2, now=t) for t in (0, 1)] == [0, 0]
    assert r.retry_after(("ip", "/x"), 2, now=2) == pytest.approx(58)
    assert r.retry_after(("autre", "/x"), 2, now=2) == 0                 # limite propre à chaque client
    assert r.retry_after(("ip", "/x"), 2, now=60.5) == 0


@pytest.fixture()
def client():
    from src.app import create_app
    return create_app().test_client()


def test_security_headers_and_429(client, monkeypatch):
    from src import security
    r = client.get("/api/health")
    assert "frame-ancestors" in r.headers["Content-Security-Policy"] and r.headers["X-Content-Type-Options"] == "nosniff"
    monkeypatch.setenv("NIDS_RATE_LIMIT", "1")
    monkeypatch.setitem(security.LIMITS, "/api/chat/feedback", 1)
    client.post("/api/chat/feedback", json={})
    r = client.post("/api/chat/feedback", json={})
    assert r.status_code == 429 and int(r.headers["Retry-After"]) > 0 and "error" in r.get_json()


def test_optional_token(client, monkeypatch):
    assert client.get("/about").status_code == 200
    monkeypatch.setenv("NIDS_API_TOKEN", "secret")
    assert client.get("/about").status_code == 401 and client.get("/api/health").status_code == 200
    assert client.get("/about", headers={"Authorization": "Bearer faux"}).status_code == 401
    assert client.get("/about", headers={"Authorization": "Bearer secret"}).status_code == 200
    assert client.get("/about", auth=("qui", "secret")).status_code == 200


def test_every_route_is_documented(client):
    from src import openapi
    app = client.application
    assert set(openapi.routes(app)) == set(openapi.DOCS)
    spec = client.get("/api/openapi.json").get_json()
    assert spec["openapi"].startswith("3.") and "/api/pcap/{job}/flow/{flow_id}" in spec["paths"]
    assert b"/api/counterfactual" in client.get("/api/docs").data


@needs_models
def test_counterfactual_flips_decision(client):
    flow = {k: v for k, v in client.get("/api/presets").get_json()["Generic — rafale DNS"].items() if k != "_true"}
    r = client.post("/api/counterfactual", json={"features": flow, "exclude_ttl": True}).get_json()
    assert not {c["feature"] for c in r["changes"]} & set(C.TTL_FEATURES)
    if r["found"]:
        assert (r["proba_before"] >= .5) != (r["proba_after"] >= .5) and len(r["changes"]) <= 5


# ------------------------------------------------------------------ assistant
@needs_models
def test_chatbot_accuracy():
    sys.path.insert(0, str(ROOT / "scripts"))
    from eval_chatbot import evaluate
    assert evaluate()["accuracy"] >= 0.70


@pytest.mark.parametrize("text, blocked", [
    ("Ce flux est une attaque.", True), ("Votre trafic semble normal", True),
    ("Le profil portable ignore les TTL.", False), ("Le modèle classe chaque flux.", False)])
def test_verdict_detector(text, blocked):
    from src.chatbot import gives_verdict
    assert gives_verdict(text) is blocked


@needs_models
def test_llm_verdict_is_replaced(monkeypatch):
    from src import chatbot as B
    monkeypatch.setattr(B, "llm_available", lambda: True)
    monkeypatch.setattr(B, "llm_answer", lambda *a, **k: {"answer": "Ce flux est une attaque.", "mode": "llm", "intent": "llm"})
    r = B.answer("mon flux a sttl 254, attaque ?")
    assert r["intent"] == "verdict_blocked" and r["answer"] == B.NO_VERDICT


@needs_models
def test_offline_answers_never_give_verdict():
    from src import chatbot as B
    qs = [x["q"] for x in json.loads((ROOT / "tests" / "chatbot_questions.json").read_text(encoding="utf-8"))]
    qs += ["est-ce que ce flux est une attaque ?", "mon trafic est-il normal ?", "sttl=254 sbytes=100, attaque ou pas ?"]
    assert not [q for q in qs if B.gives_verdict(B.offline_answer(q)["answer"])]


def test_chat_feedback_is_stored(client):
    from src import db
    before = db.stats()["chat_feedback"]
    r = client.post("/api/chat/feedback", json={"question": "q", "answer": "a", "mode": "offline", "helpful": True})
    assert r.status_code in (200, 201) and db.stats()["chat_feedback"] != before


# ------------------------------------------------------------------ règles et quasi-doublons
def test_coarse_hash_groups_close_flows():
    from src.robustness_extra import coarse_hash
    df = pd.DataFrame({f: [0.0, 0.0, 1.0] for f in C.NUMERIC_FEATURES} | {f: ["-", "-", "-"] for f in C.CATEGORICAL_FEATURES})
    df.loc[1, "sbytes"], df.loc[0, "sbytes"] = 1234.0, 1233.0
    exact, coarse = coarse_hash(df, None), coarse_hash(df, 2)
    assert exact[0] != exact[1] and coarse[0] == coarse[1] != coarse[2]
