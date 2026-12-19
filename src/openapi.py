"""Description de l'API REST (OpenAPI 3.0), construite à partir des routes réelles de l'application.

``DOCS`` est la seule documentation à tenir à jour : la page /api/docs, /api/openapi.json et le tableau de la page
Documentation en dérivent. Un test vérifie que chaque route /api y figure.
"""
from __future__ import annotations

import re

_FLOW = {"features": {"type": "object", "description": "39 features UNSW-NB15 (nom : valeur)"},
         "model": {"type": "string", "description": "clé du modèle ; vide = meilleur en CV"},
         "profile": {"type": "string", "enum": ["full", "portable"], "description": "full ou portable (sans TTL)"},
         "threshold": {"type": "number", "default": 0.5, "description": "seuil d'alerte, entre 0 et 1"}}
_TASK = [("task", "binary ou multiclass"), ("profile", "full ou portable")]

# (méthode, chemin Flask) -> {s: résumé, q: paramètres d'URL, b: corps JSON, f: formulaire multipart}
DOCS: dict[tuple[str, str], dict] = {
    ("GET", "/api/health"): {"s": "État des artefacts et compatibilité du schéma de features"},
    ("GET", "/api/overview"): {"s": "Résumé du jeu de données et des meilleurs modèles"},
    ("GET", "/api/model-info"): {"s": "Meilleurs modèles, features, versions"},
    ("GET", "/api/models"): {"s": "Métriques, courbes et résultats de CV", "q": _TASK},
    ("GET", "/api/models/list"): {"s": "Modèles utilisables pour la prédiction", "q": _TASK},
    ("GET", "/api/models/external"): {"s": "Modèles volumineux téléchargeables (Google Drive)"},
    ("POST", "/api/models/external/download"): {"s": "Lance le téléchargement d'un modèle", "b": {"file": {"type": "string"}}},
    ("GET", "/api/models/external/status"): {"s": "Avancement d'un téléchargement", "q": [("file", "nom du fichier")]},
    ("POST", "/api/predict"): {"s": "Classe un flux (décision, catégorie, SHAP, cluster)", "b": _FLOW},
    ("POST", "/api/counterfactual"): {"s": "Petits changements qui inversent la décision", "b": {
        **_FLOW, "exclude_ttl": {"type": "boolean", "description": "ne pas modifier les TTL"}}},
    ("GET", "/api/real/results"): {"s": "Trafic réel : données, scores et limites des modèles par conversation"},
    ("GET", "/api/real/exercises"): {"s": "Trafic réel : exercices de test (vraies infections), jamais utilisés à l'entraînement"},
    ("POST", "/api/real/exercise"): {"s": "Trafic réel : télécharge le PCAP officiel d'un exercice et compare au corrigé (corps JSON : date, model, mode)"},
    ("POST", "/api/real/analyze"): {"s": "Trafic réel : analyse une capture par conversation client-serveur", "f": {
        "file": {"type": "string", "format": "binary", "description": ".pcap, .pcapng, .cap, ou .zip chiffré de malware-traffic-analysis.net"},
        "model": {"type": "string", "description": "clé du modèle ; vide = meilleur en validation croisée"},
        "mode": {"type": "string", "enum": ["balanced", "strict"], "default": "balanced", "description": "seuil d'alerte"}}},
    ("GET", "/api/presets"): {"s": "Exemples réels pour le formulaire de prédiction"},
    ("POST", "/api/pcap"): {"s": "Analyse une capture (.pcap, .pcapng) ou un CSV de flux", "f": {
        "file": {"type": "string", "format": "binary", "description": "fichier à analyser"},
        "demo": {"type": "string", "description": "ou nom d'une capture de démonstration"},
        "profile": _FLOW["profile"], "model": _FLOW["model"], "threshold": _FLOW["threshold"],
        "ct_mode": {"type": "string", "enum": ["block", "sliding"], "description": "block ou sliding"},
        "window": {"type": "integer", "default": 100, "description": "connexions par fenêtre ct_* (10 à 1000)"},
        "idle_timeout": {"type": "number", "default": 60, "description": "inactivité (s) qui termine un flux"}}},
    ("GET", "/api/pcap/<job>/flow/<int:flow_id>"): {"s": "Explication d'un flux d'une analyse"},
    ("GET", "/api/pcap/<job>/download"): {"s": "CSV des tuples et des prédictions"},
    ("GET", "/api/csv-template"): {"s": "Modèle de CSV pour la prédiction par lot"},
    ("GET", "/api/sample-csv"): {"s": "300 flux du jeu de test, avec étiquettes"},
    ("GET", "/api/eda/options"): {"s": "Filtres disponibles du dashboard"},
    ("POST", "/api/eda"): {"s": "Statistiques filtrées du dashboard"},
    ("GET", "/api/eda/missing"): {"s": "Valeurs manquantes avant et après nettoyage"},
    ("GET", "/api/stats"): {"s": "Tests statistiques"},
    ("GET", "/api/quality"): {"s": "Doublons, étiquettes contradictoires, fuite train/test, valeurs extrêmes"},
    ("GET", "/api/robustness"): {"s": "Audits de robustesse"},
    ("GET", "/api/importance"): {"s": "Importance des features"},
    ("GET", "/api/unsupervised"): {"s": "Clustering et détection d'anomalies"},
    ("GET", "/api/dendrogram"): {"s": "Coordonnées d'un dendrogramme", "q": [("method", "ward, complete, average ou single")]},
    ("GET", "/api/rules"): {"s": "Règles d'association"},
    ("GET", "/api/extractor"): {"s": "Les 47 features et la fidélité de l'extracteur"},
    ("GET", "/api/history"): {"s": "Historique SQLite", "q": [("only_attacks", "1 = attaques seulement")]},
    ("POST", "/api/history/prediction"): {"s": "Enregistre une prédiction (recalculée côté serveur)", "b": {
        **_FLOW, "note": {"type": "string", "description": "texte libre"}}},
    ("DELETE", "/api/history/<table>"): {"s": "Vide une table (predictions ou analyses)"},
    ("DELETE", "/api/history/<table>/<int:row_id>"): {"s": "Supprime une ligne de l'historique"},
    ("GET", "/api/history/export/<table>"): {"s": "Export CSV de l'historique"},
    ("POST", "/api/chat"): {"s": "Assistant (jamais un verdict de détection)", "b": {
        "message": {"type": "string", "description": "question"}, "page": {"type": "string", "description": "page courante"}}},
    ("GET", "/api/chat/info"): {"s": "Mode de l'assistant et suggestions", "q": [("page", "page courante")]},
    ("POST", "/api/chat/feedback"): {"s": "Avis sur une réponse de l'assistant", "b": {
        "question": {"type": "string"}, "answer": {"type": "string"},
        "helpful": {"type": "boolean", "description": "réponse utile ou non"}}},
    ("GET", "/api/openapi.json"): {"s": "Cette description, au format OpenAPI 3.0"},
}
HIDDEN = {"/api/docs"}          # page HTML, pas un point d'accès


def routes(app) -> list[tuple[str, str]]:
    return sorted({(m, r.rule) for r in app.url_map.iter_rules() if r.rule.startswith("/api/") and r.rule not in HIDDEN
                   for m in r.methods - {"HEAD", "OPTIONS"}}, key=lambda t: (t[1], t[0]))


def table(app) -> list[dict]:
    """Lignes du tableau affiché dans l'application."""
    out = []
    for m, p in routes(app):
        d = DOCS.get((m, p), {})
        params = [{"name": n, "description": x} for n, x in d.get("q", [])]
        for kind in ("b", "f"):
            params += [{"name": n, "description": v.get("description", v["type"])} for n, v in d.get(kind, {}).items()]
        out.append({"method": m, "path": p, "summary": d.get("s", ""), "params": params})
    return out


def spec(app) -> dict:
    paths: dict[str, dict] = {}
    for m, p in routes(app):
        d = DOCS.get((m, p), {})
        params = [{"name": n, "in": "path", "required": True, "schema": {"type": "integer" if t else "string"}}
                  for t, n in re.findall(r"<(int:)?(\w+)>", p)]
        params += [{"name": n, "in": "query", "description": x, "schema": {"type": "string"}} for n, x in d.get("q", [])]
        op: dict = {"summary": d.get("s", ""), "parameters": params, "responses": {"200": {"description": "Succès"}}}
        for kind, ctype in (("b", "application/json"), ("f", "multipart/form-data")):
            if kind in d:
                op["requestBody"] = {"content": {ctype: {"schema": {"type": "object", "properties": d[kind]}}}}
        if m != "GET":
            op["responses"]["400"] = {"description": "Requête invalide ; corps : objet JSON avec un champ error"}
        paths.setdefault(re.sub(r"<(?:int:)?(\w+)>", r"{\1}", p), {})[m.lower()] = op
    return {"openapi": "3.0.3", "info": {"title": "NIDS UNSW-NB15", "version": "1.0",
                                         "description": "API de l'application de détection d'intrusions réseau."},
            "paths": paths}
