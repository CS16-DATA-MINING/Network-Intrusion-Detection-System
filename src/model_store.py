"""Modèles volumineux hébergés hors de GitHub (Google Drive), téléchargés à la demande.

La liste est dans ``models/external_models.json`` : fichier, nom affiché, taille, empreinte SHA-256 et identifiant
Google Drive. Un modèle n'est proposé que s'il est absent du disque ET qu'un identifiant Drive est renseigné ;
sinon rien n'apparaît dans l'application. Le fichier est vérifié (taille + SHA-256) avant d'être mis en place.

En ligne de commande : ``python scripts/download_models.py``.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import urllib.parse
import urllib.request
from pathlib import Path

from src import config as C

CATALOG = C.MODELS_DIR / "external_models.json"
DRIVE_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
CHUNK = 1 << 20  # 1 Mo

# état des téléchargements lancés depuis l'application : fichier -> {status, done, total, error}
JOBS: dict[str, dict] = {}
_LOCK = threading.Lock()


def catalog() -> list[dict]:
    if not CATALOG.exists():
        return []
    return json.loads(CATALOG.read_text(encoding="utf-8")).get("models", [])


def target(entry: dict) -> Path:
    return C.ALL_MODELS_DIR / entry["file"]


def missing() -> list[dict]:
    """Modèles téléchargeables : absents du disque et dotés d'un identifiant Google Drive."""
    from src.models import LIGHT
    if LIGHT:          # hébergement à 512 Mo : ces modèles ne seraient de toute façon pas chargés
        return []
    out = []
    for e in catalog():
        if e.get("gdrive_id") and not target(e).exists():
            job = JOBS.get(e["file"], {})
            out.append({**{k: e[k] for k in ("file", "name", "task", "profile", "size_bytes")},
                        "status": job.get("status", "missing"), "done": job.get("done", 0),
                        "error": job.get("error")})
    return out


def _open(file_id: str):
    """Ouvre le flux de téléchargement ; gère la page d'avertissement de Drive (fichiers non analysables)."""
    req = urllib.request.Request(DRIVE_URL.format(id=file_id), headers={"User-Agent": "nids-model-download"})
    resp = urllib.request.urlopen(req, timeout=60)
    if "text/html" not in resp.headers.get("Content-Type", ""):
        return resp
    page = resp.read().decode("utf-8", "replace")
    fields = dict(re.findall(r'name="([^"]+)" value="([^"]*)"', page))
    action = re.search(r'action="([^"]+)"', page)
    if not fields or not action:
        raise RuntimeError("Google Drive n'a pas renvoyé le fichier : vérifiez qu'il est partagé "
                           "« Tous les utilisateurs disposant du lien ».")
    url = action.group(1).replace("&amp;", "&") + "?" + urllib.parse.urlencode(fields)
    return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "nids-model-download"}),
                                  timeout=60)


def download(entry: dict, progress=None) -> Path:
    """Télécharge, vérifie (taille, SHA-256) puis met le modèle en place. Lève une erreur explicite sinon."""
    dest = target(entry)
    if dest.exists():
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    sha, done = hashlib.sha256(), 0
    try:
        with _open(entry["gdrive_id"]) as resp, open(tmp, "wb") as f:
            while chunk := resp.read(CHUNK):
                f.write(chunk)
                sha.update(chunk)
                done += len(chunk)
                if progress:
                    progress(done, entry["size_bytes"])
        if done != entry["size_bytes"] or sha.hexdigest() != entry["sha256"]:
            raise RuntimeError(f"Fichier reçu incomplet ou différent ({done / 1e6:.1f} Mo, empreinte "
                               f"{sha.hexdigest()[:12]}…) : téléchargement annulé.")
        tmp.replace(dest)
    finally:
        tmp.unlink(missing_ok=True)
    return dest


def start(file: str) -> dict:
    """Lance le téléchargement en arrière-plan (un seul à la fois par fichier)."""
    entry = next((e for e in catalog() if e["file"] == file and e.get("gdrive_id")), None)
    if entry is None:
        raise KeyError(f"Modèle inconnu ou sans lien Google Drive : {file}")
    with _LOCK:
        if JOBS.get(file, {}).get("status") == "running":
            return JOBS[file]
        JOBS[file] = {"status": "running", "done": 0, "total": entry["size_bytes"], "error": None}

    def run():
        try:
            download(entry, lambda d, t: JOBS[file].update(done=d))
            JOBS[file].update(status="done")
        except Exception as e:  # noqa: BLE001 — l'erreur est affichée dans l'application
            JOBS[file].update(status="error", error=str(e))

    threading.Thread(target=run, daemon=True).start()
    return JOBS[file]


def status(file: str) -> dict:
    job = JOBS.get(file)
    if job is None:
        return {"status": "done" if any(e["file"] == file and target(e).exists() for e in catalog()) else "missing"}
    return job
