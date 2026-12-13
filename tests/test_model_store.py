"""Téléchargement des modèles volumineux hors GitHub (Google Drive simulé par une URL file://)."""
import hashlib
import json

import pytest

from src import model_store as M


@pytest.fixture
def store(tmp_path, monkeypatch):
    src = tmp_path / "drive" / "ID123"
    src.parent.mkdir()
    src.write_bytes(b"modele-factice" * 1000)
    cat = tmp_path / "external_models.json"
    entry = {"file": "big.joblib", "name": "Gros modèle", "task": "multiclass", "profile": "full",
             "size_bytes": src.stat().st_size, "sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "gdrive_id": "ID123"}
    cat.write_text(json.dumps({"models": [entry]}), encoding="utf-8")
    dest = tmp_path / "all"
    dest.mkdir()
    monkeypatch.setattr(M, "CATALOG", cat)
    monkeypatch.setattr(M.C, "ALL_MODELS_DIR", dest)
    monkeypatch.setattr(M, "DRIVE_URL", (tmp_path / "drive").as_uri() + "/{id}")
    M.JOBS.clear()
    return entry, dest, cat


def test_missing_lists_model_until_downloaded(store):
    entry, dest, _ = store
    assert [m["file"] for m in M.missing()] == ["big.joblib"]
    M.download(entry)
    assert (dest / "big.joblib").exists() and M.missing() == []


def test_no_link_means_nothing_offered(store):
    entry, _, cat = store
    cat.write_text(json.dumps({"models": [{**entry, "gdrive_id": ""}]}), encoding="utf-8")
    assert M.missing() == []


def test_corrupted_download_is_rejected(store):
    entry, dest, _ = store
    with pytest.raises(RuntimeError, match="incomplet ou différent"):
        M.download({**entry, "sha256": "0" * 64})
    assert not any(dest.iterdir())          # ni fichier final ni fichier partiel


def test_api_hides_banner_without_link():
    from src.app import app
    r = app.test_client().get("/api/models/external")
    assert r.status_code == 200 and isinstance(r.get_json(), list)
