# Guide d'installation et d'utilisation de l'application NIDS

Ce guide accompagne le `README.md` : il explique pas à pas comment installer le projet, lancer
l'application web, vérifier chaque page et résoudre les problèmes courants. Aucune connaissance
préalable du projet n'est nécessaire.

---

## 1. Ce qu'il faut avant de commencer

| Élément | Détail |
|---|---|
| Python | 3.10 ou plus récent (testé en **3.13**) |
| Git | pour cloner le dépôt |
| Mémoire | 8 Go de RAM (l'application seule utilise ~700 Mo, ~310 Mo en mode léger) |
| Disque | ~1,5 Go (2 Go si vous téléchargez les CSV bruts) |
| Navigateur | Edge, Chrome ou Firefox récent |

Vérifier la version de Python :

```bash
python --version          # Linux / macOS : python3 --version
```

---

## 2. Installation

### Étape 1 — Récupérer le projet
```bash
git clone <URL-du-dépôt>
cd Network-Intrusion-Detection-System
```

### Étape 2 — Créer un environnement virtuel
Il isole les paquets du projet du reste de l'ordinateur.

```bash
python -m venv .venv
```

| Système | Activation |
|---|---|
| Windows (PowerShell) | `.venv\Scripts\Activate.ps1` |
| Windows (invite de commandes) | `.venv\Scripts\activate.bat` |
| Linux / macOS | `source .venv/bin/activate` |

`(.venv)` apparaît alors au début de la ligne. Réactivez-le à chaque nouveau terminal.

### Étape 3 — Installer les paquets

| Je veux… | Commande |
|---|---|
| Tout faire (application, notebooks, tests, rapport) | `pip install -r requirements.txt` |
| Seulement l'application | `pip install -r deploy/requirements-app.txt` |

> **Important :** les modèles `.joblib` ne se rechargent correctement qu'avec les versions exactes de
> `requirements.txt` (scikit-learn **1.9.1**, xgboost 3.4.1). Vérifiez avec `pip show scikit-learn`.

### Étape 4 — Les données
Le dépôt contient déjà le jeu **préparé** (`data/interim/`, `data/processed/train.csv` et `test.csv`) et les
captures de démonstration (`data/pcaps/`) : l'application et l'entraînement fonctionnent sans téléchargement.

Les CSV **bruts** (~586 Mo, 4 fichiers) ne servent qu'à refaire l'échantillonnage (`src.prepare_data`) et
à l'analyse de fidélité de l'extracteur. Pour les obtenir :

```bash
python scripts/download_data.py           # via l'API Kaggle (miroir mrwellsdavid/unsw-nb15)
python scripts/download_data.py --check   # vérifie le nombre de lignes de data/raw/*.csv
```
ou téléchargement manuel depuis https://research.unsw.edu.au/projects/unsw-nb15-dataset (dossier *CSV Files*),
fichiers à placer dans `data/raw/`.

### Étape 5 — Les modèles entraînés
Les pages de prédiction ont besoin de `models/binaire/`, `models/multiclasse/` et `models/all/registry.json`.

- **S'ils sont déjà dans `models/`**, passez à l'étape 6.
- **Sinon**, entraînez-les (≈ 3 h sur 8 Go de RAM) :
  ```bash
  python scripts/train.py          # même code que le notebook 03 ; reprend là où il s'est arrêté
  python -m src.run_unsupervised   # clustering, anomalies, règles d'association
  python -m src.run_analysis       # statistiques, importances, ablation, fidélité PCAP
  python -m src.run_robustness     # audits : seuil, latence, CV par groupe, classes rares, calibration, bruit, dérive
  ```
  Avec ≥ 16 Go de RAM : `NIDS_JOBS=4 python scripts/train.py` (plus rapide).

### Étape 6 — Lancer l'application
Depuis le dossier principal du projet :

```bash
python app.py                       # http://127.0.0.1:5000
python app.py --port 8080           # autre port si 5000 est occupé
```

Ouvrez **http://127.0.0.1:5000** dans le navigateur. `Ctrl + C` dans le terminal arrête l'application.

---

## 3. Vérifier que tout fonctionne (page par page)

Ouvrez chaque page depuis le menu de gauche :

| Page | Ce que vous devez voir |
|---|---|
| **Accueil** | Chiffres clés du jeu de données, meilleurs modèles, schéma de la chaîne PCAP → modèle |
| **Qualité des données** | Doublons supprimés, étiquettes contradictoires, contrôle de fuite train/test, valeurs extrêmes |
| **Dashboard EDA** | Filtres (catégories, variable) et graphiques : histogrammes, boîtes, fréquences, corrélations |
| **Tests statistiques** | Normalité, Mann-Whitney, Kruskal-Wallis, Dunn, χ², Spearman |
| **Modèles & résultats** | Tableau comparatif des modèles, courbes ROC/PR, matrices de confusion, courbes de validation |
| **Robustesse & audits** | CV standard vs CV par groupe, balayage du seuil, classes rares, latence, Brown-Forsythe, calibration, bruit, dérive (PSI) |
| **Explicabilité** | Importances (5 méthodes), SHAP par catégorie, ablation, règles d'un arbre peu profond |
| **Prédiction temps réel** | Formulaire pré-rempli par des exemples ; le résultat donne normal/attaque, la catégorie et l'explication |
| **Prédiction par lot** | Dépôt d'un CSV (modèle et exemple téléchargeables), tableau des prédictions, export CSV |
| **Analyse PCAP** | Analyse d'une capture de démonstration ou de votre fichier `.pcap` : flux, alertes, chronologie |
| **Non supervisé** | Comparaison des algorithmes de clustering, projection ACP, dendrogramme AGNES |
| **Règles d'association** | Règles Apriori filtrables (support, confiance, lift) |
| **Génération des tuples** | Les 47 features calculées depuis un PCAP et la fidélité de l'extracteur |
| **Historique** | Prédictions enregistrées et analyses passées (base SQLite locale), export CSV |
| **Documentation** | Problématique, méthodologie, API, FAQ |

En bas à droite, le bouton **Assistant NIDS** ouvre le chatbot (voir section 5).

**Test rapide de la prédiction :** page *Prédiction temps réel* → choisir l'exemple « Normal — HTTP » → *Prédire* :
le résultat doit être « Normal ». Avec l'exemple « Exploits — HTTP » : « Attaque », catégorie Exploits. Saisir `-5`
dans `sbytes` doit afficher une erreur de saisie (contrôle des valeurs négatives).

> Les exemples « DoS » et « Backdoor » sont bien détectés comme attaques, mais leur **catégorie** peut sortir
> différente (Shellcode, DoS…) : ces familles partagent des vecteurs identiques dans UNSW-NB15 (voir la page
> *Qualité des données*, « étiquettes contradictoires »). C'est une limite connue des données, pas une panne.

---

### Tester avec de vraies infections (page « Trafic réel »)

1. Lancer `python app.py`, puis ouvrir **Trafic réel** dans le menu.
2. Choisir un exercice (par exemple `2024-09-04`, le plus léger) et cliquer sur **Télécharger et tester**.
   L'application récupère le PCAP malveillant original sur malware-traffic-analysis.net, l'analyse et compare au corrigé.
3. Pour une autre capture, la déposer dans la zone prévue : `.pcap`, `.pcapng`, `.cap`, ou un `.zip` chiffré de
   malware-traffic-analysis.net, sans le renommer (la date sert à retrouver le mot de passe).
4. Pour son propre trafic : l'enregistrer quelques minutes avec Wireshark, puis déposer le fichier `.pcapng`.

Les 10 exercices proposés n'ont jamais servi à l'entraînement. Le zip est ouvert en mémoire : rien n'est écrit sur le disque.
**Ne décompressez pas ces zips vous-même** : ils contiennent de vrais malwares et l'antivirus peut les bloquer.

## 4. Utilisation en ligne de commande

```bash
# prédire tous les flux d'une capture et exporter un CSV
python scripts/predict_pcap.py data/pcaps/demo_unsw_testbed.pcap -o predictions.csv

# régénérer les captures de démonstration
python -m src.pcap.generator
python -m src.pcap.replay
```

---

## 5. Assistant (chatbot) — optionnel

Sans configuration, l'assistant fonctionne **hors-ligne** (réponses construites à partir des résultats du projet).
Pour le mode IA, créez un fichier `.env` à la racine (il est ignoré par git : ne le commitez jamais) :

```
GROQ_API_KEY=votre_clé
```

Une clé gratuite s'obtient sur https://console.groq.com (offre gratuite limitée par minute et par jour ; au-delà,
l'assistant repasse en mode hors-ligne). Modèle par défaut : `openai/gpt-oss-120b`, modifiable avec la variable
`NIDS_GROQ_MODEL`. À défaut de clé Groq, `ANTHROPIC_API_KEY` active le mode IA avec Claude.

---

## 6. Variante Docker (sans installer Python)

Les modèles doivent exister (étape 5).

```bash
docker compose up --build          # puis http://localhost:5000
```

Pour le mode IA de l'assistant : `GROQ_API_KEY=... docker compose up --build`.

---

## 7. Tests automatiques

```bash
python -m pytest
```

Si les vrais modèles sont absents (dépôt fraîchement cloné, intégration continue GitHub), les tests construisent
automatiquement des **modèles jouets** en quelques secondes (`tests/toy_models.py`) au lieu d'être ignorés.
Pour forcer ce mode même quand les vrais modèles existent : `NIDS_TOY_MODELS=1 python -m pytest`.

---

## 8. Dépannage

| Problème | Cause probable | Solution |
|---|---|---|
| `models/all/registry.json introuvable` | modèles non entraînés ou non copiés | étape 5 |
| Les pages s'affichent mais *Prédire* renvoie une erreur | idem, ou version de scikit-learn différente | étape 5 ; `pip install -r requirements.txt` |
| `Address already in use` / port 5000 occupé | une autre application utilise le port | `python app.py --port 8080` |
| L'entraînement s'arrête (mémoire) | trop de calculs parallèles | `NIDS_JOBS=1 python scripts/train.py` (il reprend où il s'est arrêté) |
| « Fichier trop volumineux » sur la page PCAP | limite d'envoi (200 Mo par défaut) | variable `NIDS_MAX_UPLOAD_MB` |
| L'assistant indique « hors-ligne » | pas de clé, clé invalide ou limite Groq atteinte | vérifier `.env` ; réessayer après une minute |
| Page *Robustesse & audits* vide | audits non calculés | `python -m src.run_robustness` |
| Notebooks sans figures | exécutés avec `MPLBACKEND=Agg` | les ré-exécuter sans cette variable |
| Le rapport PDF n'est pas généré | Edge/Chrome introuvable | installer Edge ou Chrome, puis `python scripts/build_report.py` |
| `python` introuvable (Windows) | Python absent du PATH | réinstaller Python en cochant *Add python.exe to PATH* |
