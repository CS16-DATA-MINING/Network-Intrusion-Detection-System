"""Protections pour un déploiement public : limite de débit, en-têtes HTTP, mot de passe facultatif.

Variables d'environnement :
  * ``NIDS_RATE_LIMIT=0``  désactive la limite de débit (tests) ;
  * ``NIDS_API_TOKEN``     si définie, toute l'application exige ce secret : ``Authorization: Bearer <secret>``, ou la
    fenêtre de connexion du navigateur (nom d'utilisateur libre, secret comme mot de passe). /api/health reste ouvert.

La limite est en mémoire : elle suppose un seul processus (gunicorn --workers 1, comme dans le Dockerfile).
"""
from __future__ import annotations

import hmac
import os
import threading
import time
from collections import deque

from flask import Flask, Response, jsonify, request

# requêtes par minute et par adresse IP (la page Prédiction interroge l'API à chaque modification du formulaire)
LIMITS = {"/api/predict": 240, "/api/counterfactual": 30, "/api/pcap": 20, "/api/chat": 30,
          "/api/chat/feedback": 30, "/api/models/external/download": 5}
WINDOW_S = 60.0
CSP = ("default-src 'self'; script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
       "img-src 'self' data: blob:; connect-src 'self'; worker-src 'self' blob:; object-src 'none'; "
       "base-uri 'self'; form-action 'self'; frame-ancestors 'self'")


class RateLimiter:
    """Fenêtre glissante : au plus ``limit`` appels par ``window`` secondes et par clé."""

    def __init__(self, window: float = WINDOW_S):
        self.window = window
        self.hits: dict[tuple, deque] = {}
        self.lock = threading.Lock()

    def retry_after(self, key: tuple, limit: int, now: float | None = None) -> float:
        """0 si l'appel est accepté (et compté), sinon le nombre de secondes à attendre."""
        now = time.monotonic() if now is None else now
        with self.lock:
            if len(self.hits) > 5000:             # évite une croissance sans fin
                self.hits = {k: d for k, d in self.hits.items() if d and now - d[-1] < self.window}
            d = self.hits.setdefault(key, deque())
            while d and now - d[0] >= self.window:
                d.popleft()
            if len(d) >= limit:
                return self.window - (now - d[0])
            d.append(now)
            return 0.0


def client_ip() -> str:
    """Derrière le proxy de Render (variable RENDER définie), l'adresse du client est dans X-Forwarded-For.
    Cet en-tête n'est pas lu ailleurs : n'importe quel client pourrait le falsifier."""
    fwd = request.headers.get("X-Forwarded-For", "")
    if os.environ.get("RENDER") and fwd:
        return fwd.split(",")[0].strip()
    return request.remote_addr or "?"


def authorized(token: str) -> bool:
    auth = request.authorization
    given = None
    if auth is not None:
        given = auth.token if auth.type == "bearer" else auth.password if auth.type == "basic" else None
    return given is not None and hmac.compare_digest(given.encode(), token.encode())


def init_app(app: Flask) -> None:
    limiter = RateLimiter()

    @app.before_request
    def guard():
        token = os.environ.get("NIDS_API_TOKEN")
        if token and request.path != "/api/health" and not authorized(token):
            return Response("Authentification requise.", 401, {"WWW-Authenticate": 'Basic realm="NIDS", charset="UTF-8"'})
        limit = LIMITS.get(request.path) if request.method == "POST" else None
        if limit and os.environ.get("NIDS_RATE_LIMIT") != "0":
            wait = limiter.retry_after((client_ip(), request.path), limit)
            if wait:
                r = jsonify(error=f"Trop de requêtes : réessayez dans {int(wait) + 1} s.")
                r.status_code = 429
                r.headers["Retry-After"] = str(int(wait) + 1)
                return r
        return None

    @app.after_request
    def headers(resp):
        h = resp.headers
        h.setdefault("X-Content-Type-Options", "nosniff")
        h.setdefault("Referrer-Policy", "same-origin")
        h.setdefault("X-Frame-Options", "SAMEORIGIN")
        h.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        h.setdefault("Content-Security-Policy", CSP)
        return resp
