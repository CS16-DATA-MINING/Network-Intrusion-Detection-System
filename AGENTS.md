# Agent instructions

## Project identity
- Data-mining mini-project (2026/2027): network intrusion detection on **UNSW-NB15**, hybrid track
  (supervised classification + clustering/anomaly detection + association rules) with a Flask web app.
- Targets: `label` (0 normal / 1 attack) and `attack_cat` (Normal + 9 families, `Backdoors` normalised to `Backdoor`).
- `README.md` is the human guide; this file holds invariants for agents. Anonymity: only student codes (team: CS16 lead, CS10, CS26, CS27, RSD07), never real names.

## Single source of truth
- `src/features.py` defines `RAW_COLUMNS` (49), `FEATURES` (39 = 36 numeric + proto/state/service), groups, `ID_COLUMNS`,
  `EXCLUDED_NOISE` (stcpb, dtcpb), `TTL_FEATURES`; `src/config.py` re-exports them and holds all paths.
  Training and PCAP inference both use `FEATURES`. Never add a model feature that `src/pcap` cannot produce.
- Identifiers (srcip, sport, dstip, dsport, stime, ltime) are display-only, never model inputs.

## Layout
- `data/raw/` original CSVs (read-only, git-ignored) · `data/interim/` raw sample + cleaned set · `data/processed/` train/test + split metadata · `data/pcaps/` demo captures + per-flow ground truth (versioned).
- `models/binaire/` and `models/multiclasse/`: deployed `pipeline.joblib` + `metadata.json` (best on CV, full profile).
  `models/all/`: every compared model `{task}_{profile}_{key}.joblib`, `registry.json`, `unsupervised.joblib`, `linkages.joblib`.
- `reports/metrics/` (CSV tables, `curves.json`, `analysis.json`, `unsupervised.json`, `learning_curves.json`, `train_log.txt`), `reports/figures/eda/` (notebooks 01–02) and `reports/figures/evaluation/`.
- Notebooks: `01_eda_and_cleaning`, `02_preprocessing_encoding`, `03_model_training_evaluation` (names imposed by the course), `04_clustering`, `05_regles_association`, `06_explicabilite`, `07_extraction_pcap`.

## Workflow (run from repo root)
1. `python -m src.prepare_data` — stratified sample (60k normal + ≤8k per attack class, `random_state=42`), cleaning, 80/20 split stratified on `attack_cat`.
2. **Training happens in notebook 03** (`src/train.py`: `start` → `train_task` per (task, profile) → `deploy`); `python scripts/train.py` runs the same code. Resumable (skips finished tasks). `NIDS_JOBS` controls parallelism (default 2: the dev machine has 8 GB RAM and was OOM-killed at higher values). Search budgets are deliberately reduced (see `src/models.py`).
3. Notebooks 04–07 (`src.run_unsupervised`, `src.run_analysis` need trained models).
   `python -m src.run_robustness` (14 audits: group CV, threshold scan, latency, rare classes, Brown-Forsythe, calibration, noise, PSI drift + `src/robustness_extra.py`: OOF threshold, calibration of all models, near-duplicates/repeated vectors, subgroups, rule detector, hierarchical + reject; `--only` runs a subset) → `reports/metrics/robustness.json`,
   read by notebook 03 §13, the `/robustness` page and the report. It is an audit only: never changes model selection.
   `python scripts/capture_screenshots.py` → `reports/figures/app/` (report figures).
4. `python scripts/update_readme_results.py`, `python scripts/build_report.py`, `python app.py`, `python -m pytest`.
   Checks: `python scripts/verify_artifacts.py` (registry ↔ files ↔ CSVs ↔ deployed, train/test hashes), `python scripts/eval_chatbot.py`
   (held-out questions `tests/chatbot_questions.json`: never tune the matcher on them), `python scripts/download_data.py --check` (raw SHA-256 in `data/raw_sha256.json`).
   Dev tools: `requirements-dev.txt`, `pyproject.toml` (ruff; mypy only on the annotated new modules), `.pre-commit-config.yaml`; CI = lint + tests on 3.12/3.13 with a coverage gate.
   Tests: without real models (or with `NIDS_TOY_MODELS=1`) `tests/conftest.py` builds toy models (`tests/toy_models.py`)
   in a temp dir via `NIDS_MODELS_DIR`; tests must never write into `reports/` (redirect `C.METRICS_DIR` to `tmp_path`).

## Artifact contract
- `schema_hash` (`src/integrity.py`) is stored in the registry and both `metadata.json`; `load_model`/`load_deployed` refuse a mismatch, `/api/health` reports it. Retraining writes it.
- Model files are full sklearn `Pipeline(prep -> clf)`; multiclass labels are integer indices into `registry["class_names"]` (= `ATTACK_CATEGORIES` order).
- `registry["best"][profile][task]` is chosen on the **CV score**, never on test. `src.models.predict_flows` uses the deployed pipelines by default.
- Preprocessing is fitted on train only (inside the pipeline, so re-fitted per CV fold). Never fit on test, never re-split.

## Real-traffic part (`src/real/`, independent of UNSW-NB15)
- Unit = conversation (client, external server, port, proto, 30-min window). `sessions.FEATURES` is the only schema; needs `data/reference/popular_domains.txt.gz`.
- `scripts/download_real_traffic.py` → `python -m src.real.build` → `python -m src.real.train` (resumable, memo in `data/raw/real_traffic/_train`; delete it after changing grids or features).
  Outputs: `data/processed/real/`, `models/real/`, `reports/metrics/real_traffic.json`; read by `/real`, notebooks 08–09 (`notebooks/build_real_notebooks.py`) and the report.
- Training uses `models.TRAIN_SOURCES` only (malware of 2009-2017 excluded: it lowered CV). `infections` rows keep only servers cited by the author.
- Split by capture/date; model and thresholds chosen on CV over `exercises` rows only, never on test/external. Always report the "unpopular domain" rule next to the models.
- `data/raw/real_traffic/` and `data/raw/mta_*` hold live malware: never stage, never extract to disk.

## PCAP extractor (`src/pcap/`)
- Reimplements the thesis framework (Argus + Bro-IDS + Alg. 3.2–3.9). Output: exactly the 47 non-target `RAW_COLUMNS` in official order.
- Validated formulas (keep them): `sload=(sbytes-sbytes/spkts)*8/dur`, `smeansz=round(sbytes/spkts)`, `tcprtt=synack+ackdat`, `ct_state_ttl` rules (Alg. 3.3), `is_sm_ips_ports`. `ct_*` are approximate (block-of-100 default, sliding option).
- `generator.py` writes demo PCAPs + per-flow ground truth to `data/pcaps/` (versioned, small).

## Data & git hygiene
- `data/raw/` UNSW CSVs are git-ignored (never stage them); `data/interim/` and `data/processed/` (sample, cleaned set, train/test) are versioned so a clone runs without retraining. Legacy notebooks were `git mv`-ed to the new names (history kept); two leftovers remain in `notebooks/archive/`.
- `DM_PROJECT/`, `Firewall-Traffic-Analyzer/` and the PDFs at the root are reference material, git-ignored.
- Report: `docs/Rapport_MiniProject.pdf` is generated from artifacts by `scripts/build_report.py` (Edge/Chrome headless).

## Assistant, tour, deployment
- Security (`src/security.py`): per-IP rate limit on POST routes (`NIDS_RATE_LIMIT=0` disables; tests set it), CSP and headers, optional `NIDS_API_TOKEN` (Bearer or Basic) protecting everything but `/api/health`. CSP has no `unsafe-eval`: check Plotly pages after changes. Every `/api/*` route must be documented in `src/openapi.py` `DOCS` (test enforces it; `/api/docs`, `/api/openapi.json`, about table derive from it).
- Known data bias: exact duplicates are removed before the split, so the 1,648 test vectors also present in train always carry another label there; the stacking's test lead over other multiclass models comes from this (robustness §9). Report scores on never-seen vectors when comparing models.
- `src/chatbot.py` (+ `/api/chat`, `static/js/chat.js`): help tool only, never a detection verdict (course rule: LLMs only as
  application assistants). Offline intent matcher by default; LLM mode if `GROQ_API_KEY` (Groq, preferred) or `ANTHROPIC_API_KEY`
  is set in the environment or in `.env` (versioned by team decision: public free Groq key; if revoked, replace it there or set
  `GROQ_API_KEY` on Render), with automatic fallback to offline.
  Answers must quote artifact numbers, never hard-coded ones.
- `static/js/tour.js`: first-visit guided tour (localStorage keys `nids_tour_done`, `nids_tour_step`); step selectors must exist in the templates.
- `Dockerfile` / `docker-compose.yml` / `deploy/requirements-app.txt` (pins identical to `requirements.txt`, `xgboost-cpu` on Linux);
  gunicorn must stay at **1 worker** (PCAP jobs live in `services.JOBS` memory). Raw CSVs are not copied into the image.
- `render.yaml`: Render builds the Dockerfile straight from GitHub (free plan, 512 MB) with `NIDS_LIGHT=1`; measured ~245 MB peak.
  No inline comments in the Dockerfile (a quote in one broke the build).

## Editing and validation
- Notebooks are generated by `notebooks/build_notebooks.py`: edit the builder, not the .ipynb JSON. Execute without `MPLBACKEND=Agg` so figures are embedded.
- After changing evaluation code, re-run training/analysis; never report stale metrics. Do not claim the full workflow passed unless it was run end to end.
