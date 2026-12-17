"""Base de données SQLite de l'application : historique des prédictions et des analyses.

Rôle : garder une trace de ce que l'utilisateur a analysé (prédictions manuelles enregistrées,
analyses PCAP / CSV par lot) pour pouvoir les consulter, les filtrer et les exporter depuis
la page « Historique ». SQLite est inclus dans Python : aucun serveur à installer.

Emplacement : ``data/app/nids_history.sqlite`` (modifiable avec la variable ``NIDS_DB``).
Le fichier est créé automatiquement au premier usage et n'est jamais versionné.
"""
from __future__ import annotations

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, UTC
from pathlib import Path

from src import config as C

DB_PATH = Path(os.environ.get("NIDS_DB", C.DATA_DIR / "app" / "nids_history.sqlite"))
_LOCK = threading.Lock()

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL,
    source      TEXT    NOT NULL,              -- 'manuel'
    model       TEXT,
    profile     TEXT,
    threshold   REAL,
    prediction  INTEGER NOT NULL,              -- 0 normal / 1 attaque
    proba       REAL    NOT NULL,              -- probabilité d'attaque
    category    TEXT,
    confidence  REAL,
    note        TEXT,
    features    TEXT                           -- JSON des 39 features saisies
);
CREATE TABLE IF NOT EXISTS analyses (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT    NOT NULL,
    kind         TEXT    NOT NULL,             -- 'pcap' | 'csv' | 'demo'
    filename     TEXT,
    model        TEXT,
    profile      TEXT,
    threshold    REAL,
    n_flows      INTEGER,
    n_attacks    INTEGER,
    pct_attacks  REAL,
    duration_s   REAL,
    categories   TEXT,                         -- JSON {catégorie: nombre de flux}
    recall       REAL,                         -- si vérité terrain disponible
    f1           REAL
);
CREATE TABLE IF NOT EXISTS chat_feedback (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at  TEXT    NOT NULL,
    question    TEXT    NOT NULL,
    answer      TEXT,
    mode        TEXT,                          -- 'offline' | 'llm'
    helpful     INTEGER NOT NULL               -- 1 utile / 0 pas utile
);
CREATE INDEX IF NOT EXISTS idx_pred_date ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_ana_date ON analyses(created_at);
"""


def _now() -> str:
    return datetime.now(UTC).astimezone().isoformat(timespec="seconds")


@contextmanager
def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        con = sqlite3.connect(DB_PATH, timeout=10)
        con.row_factory = sqlite3.Row
        try:
            con.executescript(SCHEMA)
            yield con
            con.commit()
        finally:
            con.close()


def log_prediction(result: dict, features: dict, model: str | None, profile: str,
                   threshold: float, note: str = "", source: str = "manuel") -> int:
    with connect() as con:
        cur = con.execute(
            "INSERT INTO predictions (created_at, source, model, profile, threshold, prediction, proba, "
            "category, confidence, note, features) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), source, model or result.get("model"), profile, float(threshold),
             int(result["prediction"]), float(result["proba"]), result.get("category"),
             result.get("category_confidence"), (note or "")[:300],
             json.dumps(features, ensure_ascii=False, default=str)))
        return int(cur.lastrowid)


def log_analysis(summary: dict, kind: str, model: str | None) -> int:
    truth = summary.get("truth") or {}
    dur = (summary.get("extraction_s") or 0) + (summary.get("prediction_s") or 0)
    with connect() as con:
        cur = con.execute(
            "INSERT INTO analyses (created_at, kind, filename, model, profile, threshold, n_flows, n_attacks, "
            "pct_attacks, duration_s, categories, recall, f1) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), kind, summary.get("filename"), model or "meilleur (CV)", summary.get("profile"),
             summary.get("threshold"), summary.get("n_flows"), summary.get("n_attacks"),
             summary.get("pct_attacks"), round(dur, 3),
             json.dumps(summary.get("cat_counts") or {}, ensure_ascii=False),
             truth.get("recall"), truth.get("f1")))
        return int(cur.lastrowid)


def log_feedback(question: str, answer: str, helpful: bool, mode: str = "") -> int:
    with connect() as con:
        cur = con.execute("INSERT INTO chat_feedback (created_at, question, answer, mode, helpful) VALUES (?,?,?,?,?)",
                          (_now(), question[:1000], answer[:4000], mode[:20], int(bool(helpful))))
        return int(cur.lastrowid)


def _rows(cur) -> list[dict]:
    return [dict(r) for r in cur.fetchall()]


def list_predictions(limit: int = 200, only_attacks: bool = False) -> list[dict]:
    q = "SELECT * FROM predictions" + (" WHERE prediction = 1" if only_attacks else "")
    with connect() as con:
        rows = _rows(con.execute(q + " ORDER BY id DESC LIMIT ?", (int(limit),)))
    for r in rows:
        r["features"] = json.loads(r["features"] or "{}")
    return rows


def list_analyses(limit: int = 200) -> list[dict]:
    with connect() as con:
        rows = _rows(con.execute("SELECT * FROM analyses ORDER BY id DESC LIMIT ?", (int(limit),)))
    for r in rows:
        r["categories"] = json.loads(r["categories"] or "{}")
    return rows


def stats() -> dict:
    with connect() as con:
        p = dict(con.execute("SELECT COUNT(*) n, COALESCE(SUM(prediction),0) attacks, "
                             "AVG(proba) mean_proba FROM predictions").fetchone())
        a = dict(con.execute("SELECT COUNT(*) n, COALESCE(SUM(n_flows),0) flows, "
                             "COALESCE(SUM(n_attacks),0) attacks FROM analyses").fetchone())
        fb = dict(con.execute("SELECT COUNT(*) n, COALESCE(SUM(helpful),0) helpful FROM chat_feedback").fetchone())
        cats = _rows(con.execute("SELECT category, COUNT(*) n FROM predictions WHERE prediction = 1 "
                                 "GROUP BY category ORDER BY n DESC"))
        days = _rows(con.execute("SELECT substr(created_at, 1, 10) day, COUNT(*) n, "
                                 "COALESCE(SUM(n_attacks),0) attacks FROM analyses GROUP BY day ORDER BY day"))
    return {"predictions": p, "analyses": a, "attack_categories": cats, "analyses_by_day": days, "chat_feedback": fb,
            "path": str(DB_PATH)}


def delete(table: str, row_id: int | None = None) -> int:
    """Supprime une ligne (row_id) ou vide la table. Retourne le nombre de lignes supprimées."""
    if table not in ("predictions", "analyses"):
        raise ValueError("Table inconnue.")
    with connect() as con:
        if row_id is None:
            cur = con.execute(f"DELETE FROM {table}")          # nom de table validé ci-dessus
        else:
            cur = con.execute(f"DELETE FROM {table} WHERE id = ?", (int(row_id),))
        return int(cur.rowcount)
