# Image de l'application web NIDS (Flask) — exécution locale sans installer Python.
#   docker build -t nids-unsw .
#   docker run --rm -p 5000:5000 nids-unsw        -> http://localhost:5000
# Mode assistant IA (optionnel) : ajouter  -e ANTHROPIC_API_KEY=...
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MPLBACKEND=Agg

WORKDIR /app

# Dépendances d'exécution uniquement (pas de Jupyter ni pytest dans l'image).
COPY deploy/requirements-app.txt ./
RUN pip install -r requirements-app.txt

# Code + artefacts nécessaires à l'application (données brutes de 560 Mo exclues : non utilisées).
COPY src/ src/
# .env facultatif : clé de l'assistant (mode IA) ; le motif .env* n'échoue pas s'il est absent
COPY app.py .env* ./
COPY models/ models/
COPY reports/ reports/
COPY data/interim/unsw_nb15_clean.csv data/interim/unsw_nb15_sample_raw.csv data/interim/
COPY data/processed/ data/processed/
COPY data/pcaps/ data/pcaps/
COPY data/reference/ data/reference/

# data/app : base SQLite de l'historique (volume conseillé) ; la plateforme peut imposer le port via $PORT.
RUN useradd --create-home nids && mkdir -p data/app && chown -R nids /app
USER nids

EXPOSE 5000
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import os,urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:%s/api/health' % os.environ.get('PORT','5000')).status==200 else 1)"

# 1 seul processus : les analyses PCAP sont gardées en mémoire (services.JOBS) ; des threads suffisent.
CMD ["sh", "-c", "exec gunicorn --bind 0.0.0.0:${PORT:-5000} --workers 1 --threads 8 --timeout 300 src.app:app"]
