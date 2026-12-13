# Guide d'équipe — organisation Git et répartition du travail

> Règle d'anonymat : uniquement les codes étudiants (CS16, CS10, CS26, CS27, RSD07) dans le code, les commits, le README et le rapport.
> La note Git (3 pts) est **individuelle** : un historique vide = 0/20 pour le membre concerné.

## Identité Git (une fois par membre)
```bash
git config user.name  "<votre code, ex. CS10>"
git config user.email "<adresse liée à votre compte GitHub>"
```

## Branches par périmètre
| Branche | Membre | Périmètre (fichiers) |
|---|---|---|
| `CS16-donnees-eda` | CS16 (chef) | `src/prepare_data.py`, `scripts/download_data.py`, `src/preprocessing.py`, `src/evaluation/`, `src/unsupervised/`, notebooks, `scripts/build_report.py`, `README.md` |
| `CS10-modeles` | CS10 | `src/models.py`, `src/train.py`, `src/evaluate.py`, `src/predict.py`, `src/run_analysis.py`, `src/run_robustness.py`, `models/`, `tests/test_predict.py` |
| `CS26-backend` | CS26 | `src/services.py`, `src/app.py`, `app.py`, `src/chatbot.py`, `src/db.py`, `tests/test_app.py`, `Dockerfile`, `.github/` |
| `CS27-interface` | CS27 | `src/templates/`, `src/static/` |
| `RSD07-pcap-rapport` | RSD07 | `src/pcap/`, `data/pcaps/`, `scripts/predict_pcap.py`, `tests/test_pcap.py`, `docs/` |

Chaque membre commite **régulièrement** sur sa branche, ouvre une Pull Request vers `main`, et un autre membre la relit.

## Messages de commit
Format : `<type>(<périmètre>): <description>` — ex. `feat(pcap): calcul de ct_state_ttl (Algorithme 3.3)`,
`fix(app): gestion des fichiers PCAP vides`, `docs(readme): tableau des résultats`.

## Avant chaque Pull Request
```bash
python -m pytest                 # tous les tests passent
python app.py                    # l'application démarre, les pages s'affichent
```
