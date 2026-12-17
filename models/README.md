# Dossier `models/` — modèles entraînés

Produits par le notebook 03 (`python scripts/train.py` lance le même code) puis par `python -m src.run_unsupervised`.
Chaque fichier `.joblib` est un **`Pipeline` scikit-learn complet** (`prep` → `clf`) : prétraitement ajusté sur le
seul jeu d'entraînement + classifieur. On lui donne directement les 39 features brutes (`src.features.FEATURES`).

## Contenu

| Chemin | Rôle | Taille |
|---|---|---|
| `binaire/pipeline.joblib` | modèle **déployé** normal / attaque (meilleur score de validation croisée, profil complet) | ~0,15 Mo |
| `binaire/metadata.json` | description du modèle déployé (voir ci-dessous) | 2 Ko |
| `multiclasse/pipeline.joblib` | modèle **déployé** 10 catégories (meilleur score de validation croisée, profil complet) | ~63 Mo |
| `multiclasse/metadata.json` | idem pour la tâche multi-classe | 2 Ko |
| `all/registry.json` | registre de **tous** les modèles comparés : fichiers, hyperparamètres retenus, métriques, meilleurs modèles | ~0,1 Mo |
| `all/{tâche}_{profil}_{modèle}.joblib` | chaque modèle comparé (ex. `binary_full_xgboost.joblib`, `multiclass_portable_knn.joblib`) | 5 Ko à 63 Mo |
| `all/unsupervised.joblib` | prétraitement + ACP + K-Means + détecteurs d'anomalies (page *Non supervisé*) | ~0,9 Mo |
| `all/linkages.joblib` | matrices de liaison AGNES pour le dendrogramme | ~0,1 Mo |

- **Tâches** : `binary` (`label` 0/1) et `multiclass` (`attack_cat`, 10 classes). Les prédictions multi-classes sont des
  **indices** dans `registry["class_names"]` (ordre de `src.features.ATTACK_CATEGORIES`).
- **Profils** : `full` (39 features) et `portable` (sans `sttl`, `dttl`, `ct_state_ttl`, propres au banc d'essai UNSW :
  plus robuste sur des captures d'autres réseaux).
- **Sélection** : `registry["best"][profil][tâche]` est choisi sur le score moyen de validation croisée (5 plis
  stratifiés communs à tous les modèles) — **jamais sur le jeu de test**.

## `metadata.json` (modèles déployés)

| Champ | Contenu |
|---|---|
| `task`, `model_key`, `model_name`, `profile` | identification du modèle |
| `features`, `categorical`, `classes` | entrées attendues et classes de sortie |
| `hyperparameters` | hyperparamètres retenus par la recherche (GridSearch / RandomizedSearch) |
| `default_threshold` | seuil de décision par défaut (binaire : 0,5) |
| `cv_score`, `cv_std` | score de sélection (F1 ou F1-macro, plis communs) |
| `test_metrics` | métriques sur le jeu de test (évaluation finale, non utilisée pour choisir) |
| `train_rows`, `test_rows`, `versions`, `deployed` | traçabilité (taille des données, versions des bibliothèques, date) |

## Utilisation en Python

```python
from src.models import load_deployed, predict_flows
import pandas as pd

pipe, meta = load_deployed("binary")              # pipeline + metadata.json
flows = pd.read_csv("data/processed/test.csv").head(5)
print(predict_flows(flows))                       # prédiction, probabilité, catégorie, confiance
```

## Versions

Les fichiers ne se rechargent correctement qu'avec les versions de `requirements.txt` (scikit-learn 1.9.1,
xgboost 3.4.1) ; elles sont enregistrées dans `registry["versions"]` et `metadata.json`.

## Fichiers non versionnés

Deux modèles ne sont pas sur GitHub (voir `.gitignore`) : `multiclass_full_voting.joblib` (63 Mo) et
`multiclass_full_extra_trees.joblib` (50 Mo). Ils ne sont pas déployés ; l'application n'affiche que les modèles dont le
fichier est présent. `python scripts/train.py` les régénère.

Ils sont prévus pour un hébergement sur Google Drive et listés dans `external_models.json` (taille, empreinte SHA-256,
identifiant Drive). Si l'un d'eux manque et que son identifiant est renseigné, la page **Modèles & résultats** affiche un bouton « Télécharger » (barre de progression,
vérification de l'empreinte, rechargement automatique) ; en ligne de commande : `python scripts/download_models.py`.
Sans identifiant Drive, ou si le fichier est déjà présent, rien n'est proposé.

## Régénérer

```bash
python scripts/train.py            # ≈ 3 h (8 Go de RAM, NIDS_JOBS=2) ; reprend là où il s'est arrêté
python scripts/train.py --fresh    # repart de zéro
python -m src.run_unsupervised     # unsupervised.joblib, linkages.joblib
```

Pour les tests, `tests/toy_models.py` construit en quelques secondes un dossier `models/` « jouet » au même format.
