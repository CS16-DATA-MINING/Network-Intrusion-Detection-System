"""Intégrité des artefacts : empreinte du schéma de features et des fichiers de données.

* ``schema_hash`` : empreinte de la liste (ordonnée) des features brutes et dérivées. Elle est écrite dans le registre
  et les métadonnées à l'entraînement ; un modèle entraîné avec un autre schéma est refusé au chargement au lieu de
  produire des prédictions silencieusement fausses.
* ``file_hash`` : SHA-256 insensible aux fins de ligne (git convertit LF en CRLF sous Windows).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src import config as C


class SchemaMismatch(RuntimeError):
    """Le modèle n'a pas été entraîné avec le schéma de features du code actuel."""


def schema_hash() -> str:
    from src.preprocessing import ENGINEERED_FEATURES
    payload = json.dumps([C.NUMERIC_FEATURES, C.CATEGORICAL_FEATURES, list(ENGINEERED_FEATURES)])
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def schema_error(meta: dict) -> str | None:
    """Message d'erreur si ``meta`` (registre ou metadata.json) ne correspond pas au code ; None sinon."""
    stored = meta.get("schema_hash")
    if stored is not None and stored != schema_hash():
        return (f"Schéma de features incompatible : modèle entraîné avec {stored}, code actuel {schema_hash()}. "
                "Relancez l'entraînement (notebook 03 ou python scripts/train.py).")
    if stored is None and meta.get("features") not in (None, C.FEATURES):
        return "La liste des features du modèle diffère de celle du code : relancez l'entraînement."
    return None


def check_schema(meta: dict) -> None:
    err = schema_error(meta)
    if err:
        raise SchemaMismatch(err)


def file_hash(path: Path, text: bool = True) -> str:
    h, carry = hashlib.sha256(), b""
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            if text:
                chunk = carry + chunk
                carry = b"\r" if chunk.endswith(b"\r") else b""
                chunk = (chunk[:-1] if carry else chunk).replace(b"\r\n", b"\n")
            h.update(chunk)
    h.update(carry)
    return h.hexdigest()
