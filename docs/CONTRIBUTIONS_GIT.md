# Matrice des contributions mesurée sur l'historique Git

> État du dépôt : branche `main` au **2026-12-13**. Codes étudiants uniquement.
> Méthode : `git blame` sur chaque fichier texte de `main` (lignes **actuellement présentes**, attribuées à l'auteur
> du commit qui les a écrites) ; les fichiers de données (`data/raw`, `data/interim`, `data/processed`), les images,
> les captures `.pcap`, les PDF et les modèles `.joblib` sont exclus du comptage de lignes.

**●** auteur principal (majorité des lignes) · **○** contribution (≥ 5 % des lignes)

| Livrable | Fichiers | CS16 | CS10 | CS26 | CS27 | RSD07 |
|---|---|:-:|:-:|:-:|:-:|:-:|
| Données : échantillonnage, nettoyage, split | `src/prepare_data.py`, `scripts/download_data.py` | ● |  |  |  |  |
| Prétraitement & tests statistiques | `src/preprocessing.py`, `src/features.py`, `src/visualization.py`, `src/evaluation/`, `tests/test_core.py` | ● | ○ |  |  |  |
| Non supervisé (clustering, anomalies, Apriori) | `src/unsupervised/`, `src/run_unsupervised.py` | ● |  |  |  |  |
| Notebooks 01–07 | `notebooks/` | ● | ○ |  |  |  |
| Modèles : entraînement, évaluation, prédiction | `src/models.py`, `src/train.py`, `src/evaluate.py`, `src/run_analysis.py`, `src/predict.py`, `scripts/train.py`, `tests/test_predict.py` |  | ● |  |  |  |
| Audits de robustesse | `src/run_robustness.py`, `tests/test_robustness.py` |  | ● | ○ |  |  |
| Application : backend Flask | `src/services.py`, `src/app.py`, `app.py`, `tests/test_app.py`, `tests/test_features_extra.py` |  |  | ● |  |  |
| Assistant, historique et modèles jouets de test | `src/chatbot.py`, `src/db.py`, `tests/test_chat.py`, `tests/conftest.py`, `tests/toy_models.py` |  |  | ● |  |  |
| Application : frontend | `src/templates/`, `src/static/` |  | ○ |  | ● |  |
| Extraction PCAP | `src/pcap/` |  |  |  |  | ● |
| Captures de démonstration, script et tests PCAP | `data/pcaps/`, `scripts/predict_pcap.py`, `tests/test_pcap.py` |  |  |  |  | ● |
| Déploiement (Docker, CI, Render) | `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `deploy/`, `.github/`, `render.yaml` |  |  | ● |  |  |
| Résultats & génération du rapport | `reports/`, `scripts/build_report.py`, `scripts/update_readme_results.py`, `scripts/capture_screenshots.py` | ● | ○ |  |  |  |
| Rapport et guide d'utilisation | `docs/` |  | ○ |  |  | ● |
| Documentation & configuration | `README.md`, `TEAM.md`, `AGENTS.md`, `requirements.txt`, `.gitignore`, `src/config.py`, `models/README.md` | ● | ○ |  |  |  |

Lignes actuellement présentes sur `main` par code (hors données, images, captures et modèles) :

| Code | Lignes | Principaux livrables |
|---|--:|---|
| CS16 | ~19 190 | notebooks (JSON inclus), résultats, prétraitement, statistiques, non supervisé, documentation |
| RSD07 | ~12 920 | extraction PCAP, démonstrations PCAP (surtout CSV de vérité terrain), rapport, contrôle de saisie |
| CS10 | ~4 330 | modèles supervisés, audits de robustesse, pages qualité / lot / historique, notebooks 01 et 03, guide |
| CS26 | ~2 540 | backend Flask, assistant, historique SQLite, tests, Docker / CI |
| CS27 | ~1 720 | interface web (gabarits, CSS, JavaScript), page Robustesse |

Pour reproduire : `git blame --line-porcelain main -- <fichier>` (champ `author-mail`), ou `git shortlog -sne main`
pour le nombre de commits.
