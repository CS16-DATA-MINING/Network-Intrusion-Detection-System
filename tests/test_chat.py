"""Tests de l'assistant (mode hors-ligne : aucune clé API nécessaire)."""
import pytest

from src import config as C

pytestmark = pytest.mark.skipif(not C.REGISTRY_FILE.exists(), reason="modèles non entraînés")


@pytest.fixture(autouse=True)
def _no_llm(monkeypatch):
    from src import chatbot  # noqa: F401 — importé d'abord : il charge .env, qu'on neutralise ensuite
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)


@pytest.mark.parametrize("q, intent", [
    ("Quel est le meilleur modèle ?", "best_model"),
    ("c'est quoi zero-r", "zero_r"),
    ("quels tests statistiques avez-vous faits", "stats"),
    ("c'est quoi sttl ?", "feature"),
    ("explique une attaque DoS", "category"),
    ("comment analyser un fichier pcap", "pcap"),
    ("kmeans et dbscan", "unsup"),
])
def test_offline_intents(q, intent):
    from src import chatbot as B
    r = B.answer(q)
    assert r["mode"] == "offline" and r["intent"] == intent and len(r["answer"]) > 20


def test_unknown_question_falls_back_to_help():
    from src import chatbot as B
    r = B.answer("zzzz qqqq")
    assert r["intent"] == "unknown" and "Je peux répondre" in r["answer"]


def test_chat_api():
    from src.app import create_app
    c = create_app().test_client()
    r = c.post("/api/chat", json={"message": "meilleur modèle", "page": "models"})
    j = r.get_json()
    assert r.status_code == 200 and j["answer"] and j["suggestions"]
    info = c.get("/api/chat/info?page=eda").get_json()
    assert info["llm"] is False and info["suggestions"]
    page = c.get("/")
    assert b"chat.js" in page.data and b"tour.js" in page.data and b'data-page="index"' in page.data


def test_llm_mode_uses_sdk_and_falls_back(monkeypatch):
    """Mode IA simulé (aucun appel réseau) : réponse du SDK utilisée, puis repli si erreur."""
    anthropic = pytest.importorskip("anthropic")
    from types import SimpleNamespace

    from src import chatbot as B
    calls = {}

    class FakeMessages:
        def create(self, **kw):
            calls.update(kw)
            return SimpleNamespace(stop_reason="end_turn",
                                   content=[SimpleNamespace(type="text", text="Réponse IA.")])

    class FakeClient:
        def __init__(self, *a, **k):
            self.beta = SimpleNamespace(messages=FakeMessages())

    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    monkeypatch.setattr(anthropic, "Anthropic", FakeClient)
    r = B.answer("bonjour", [{"role": "assistant", "content": "x"}], "eda")
    assert r == {"answer": "Réponse IA.", "mode": "llm", "intent": "llm", "provider": "anthropic"}
    assert calls["model"] == B.ANTHROPIC_MODEL and calls["messages"][0]["role"] == "user"
    assert "CONTEXTE" in calls["system"][0]["text"]

    def boom(**kw):
        raise RuntimeError("réseau")
    monkeypatch.setattr(FakeMessages, "create", lambda self, **kw: boom())
    r = B.answer("meilleur modèle")
    assert r["mode"] == "offline" and r["intent"] == "best_model" and r["llm_error"] == "RuntimeError"


def test_groq_is_default_and_falls_back(monkeypatch):
    """Groq prioritaire si GROQ_API_KEY est défini (appel HTTP simulé), puis repli hors-ligne si erreur."""
    import io
    import json
    import urllib.request

    from src import chatbot as B
    sent = {}

    def fake_urlopen(req, timeout=None):
        sent["url"], sent["body"] = req.full_url, json.loads(req.data)
        sent["auth"] = req.get_header("Authorization")
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": "Réponse Groq."}}]}).encode())

    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")          # Groq passe avant Claude
    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    assert B.llm_provider() == "groq" and B.llm_model() == B.GROQ_MODEL
    r = B.answer("bonjour", [{"role": "assistant", "content": "x"}], "eda")
    assert r == {"answer": "Réponse Groq.", "mode": "llm", "intent": "llm", "provider": "groq"}
    assert sent["url"] == B.GROQ_URL and sent["auth"] == "Bearer gsk_test"
    msgs = sent["body"]["messages"]
    assert msgs[0]["role"] == "system" and "CONTEXTE" in msgs[0]["content"] and msgs[1]["role"] == "user"

    def boom(req, timeout=None):
        raise OSError("réseau")
    monkeypatch.setattr(urllib.request, "urlopen", boom)
    r = B.answer("meilleur modèle")
    assert r["mode"] == "offline" and r["intent"] == "best_model" and r["llm_error"] == "OSError"
