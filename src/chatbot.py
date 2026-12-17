"""Assistant conversationnel de l'application NIDS.

Rôle : aider l'utilisateur à comprendre l'application et les résultats (outil
d'ASSISTANCE, jamais un modèle de prédiction — conforme au cahier des charges :
« LLM autorisés uniquement comme outils applicatifs »).

Deux modes :
  * hors-ligne (par défaut) : recherche de la question la plus proche (TF-IDF
    sur caractères) dans une base de questions/réponses ; les réponses sont
    remplies avec les VRAIS chiffres lus dans les artefacts (registry, métriques).
  * LLM (optionnel) : la question est envoyée à un LLM avec un contexte construit
    à partir des mêmes artefacts. Fournisseur choisi automatiquement :
      1. Groq (par défaut) si ``GROQ_API_KEY`` est défini — API compatible OpenAI,
         appelée en HTTP pur (aucun paquet supplémentaire) ;
      2. sinon Claude si ``ANTHROPIC_API_KEY`` est défini et le paquet ``anthropic`` installé.
    La clé peut être mise dans un fichier ``.env`` à la racine.
    En cas d'erreur, on retombe automatiquement sur le mode hors-ligne.
"""
from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from functools import lru_cache
from collections.abc import Callable

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src import config as C
from src import services as S



def _load_dotenv() -> None:
    """Charge les variables d'un fichier .env à la racine (sans écraser l'environnement)."""
    path = C.ROOT / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


_load_dotenv()

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = os.environ.get("NIDS_GROQ_MODEL", "openai/gpt-oss-120b")
ANTHROPIC_MODEL = os.environ.get("NIDS_CHAT_MODEL", "claude-opus-5-5")
MIN_SCORE = 0.30          # en dessous : question non reconnue

# --------------------------------------------------------------------- données
CATEGORY_HELP = {
    "Normal": "trafic légitime du banc d'essai (HTTP, DNS, FTP, SMTP…).",
    "Generic": "attaque générique contre des primitives cryptographiques (indépendante du chiffrement visé) ; "
               "dans UNSW-NB15 surtout des rafales DNS très courtes.",
    "Exploits": "exploitation d'une vulnérabilité connue (souvent via HTTP) d'un service ou d'un système.",
    "Fuzzers": "envoi massif de données aléatoires/malformées pour faire planter un programme ou un réseau.",
    "DoS": "déni de service : saturer une ressource pour la rendre indisponible.",
    "Reconnaissance": "collecte d'informations sur la cible (scans de ports, sondes) avant une attaque.",
    "Analysis": "attaques d'analyse : scans de ports, spam, pénétration via fichiers HTML.",
    "Backdoor": "contournement discret de l'authentification pour garder un accès distant.",
    "Shellcode": "petit code injecté (charge utile) exploitant une vulnérabilité pour obtenir un shell.",
    "Worms": "ver : programme qui se réplique seul pour se propager à d'autres machines (classe très rare).",
}

PAGE_HELP = {
    "index": "la page d'accueil résume le jeu de données et les meilleurs modèles.",
    "eda": "le dashboard EDA : statistiques descriptives, valeurs manquantes, histogrammes + KDE, fréquences "
           "catégorielles, corrélations, avec des filtres (catégorie, protocole, service) appliqués en temps réel.",
    "stats": "la page des tests statistiques : Shapiro-Wilk, Mann-Whitney U, Kruskal-Wallis, Chi², Spearman, "
             "tous corrigés par Benjamini-Hochberg.",
    "models": "la comparaison des modèles : tableau multicritère, matrices de confusion, courbes ROC et PR, "
              "scores de validation croisée.",
    "importance": "l'explicabilité : importance par impureté, gain XGBoost, SHAP, permutation et information mutuelle.",
    "predict": "la prédiction temps réel : on remplit un flux (ou un exemple prédéfini) et le modèle renvoie "
               "la décision, la probabilité et la catégorie d'attaque.",
    "pcap": "l'analyse PCAP : on dépose une capture réseau, l'extracteur reconstruit les flux (47 features) "
            "et chaque flux est classé.",
    "clustering": "le non supervisé : K-Means, PAM, AGNES, DIANA, DBSCAN, GMM et la détection d'anomalies.",
    "rules": "les règles d'association (Apriori) reliant des valeurs de features aux classes.",
    "extractor": "le détail de l'extracteur PCAP → 47 features (Argus + Bro-IDS) et sa fidélité mesurée.",
    "about": "la documentation : méthode, équipe (codes étudiants), FAQ et limites.",
    "robustness": "les audits de robustesse : fuite entre sessions, seuil, latence, calibration, bruit, dérive, "
                  "vecteurs répétés, sous-groupes, détecteur à base de règles.",
    "quality": "la qualité des données : doublons supprimés, étiquettes contradictoires, contrôle de fuite train/test "
               "et valeurs extrêmes (au-delà du P99).",
    "batch": "la prédiction par lot : on dépose un CSV de flux (modèle de CSV téléchargeable), chaque ligne est classée "
             "et, si le fichier contient les étiquettes, les prédictions sont comparées à la vérité.",
    "history": "l'historique : la base SQLite qui garde les analyses de fichiers et les prédictions enregistrées "
               "(filtrage et export CSV).",
}


def _pct(x, d=1):
    return "—" if x is None else f"{100 * x:.{d}f} %".replace(".", ",")


def _n(x):
    """Entier formaté à la française (espaces fines comme séparateur de milliers)."""
    try:
        return f"{int(x):,}".replace(",", " ")
    except (TypeError, ValueError):
        return "?"


def _best(task: str, profile: str = "full") -> dict:
    return (S.overview().get("best") or {}).get(f"{profile}_{task}", {})


# --------------------------------------------------------------------- réponses
def a_best_model(_q):
    b, m = _best("binary"), _best("multiclass")
    if not b:
        return "Les modèles ne sont pas encore entraînés (lancez le notebook 03)."
    return (f"**Détection (binaire)** : {b['name']} — F1 attaque {_pct(b['f1'], 2)}, rappel {_pct(b['recall'], 2)}, "
            f"ROC-AUC {b['roc_auc']:.4f}, fausses alertes {_pct(b['false_alarm_rate'], 2)}.\n\n"
            f"**Catégorie (10 classes)** : {m.get('name', '—')} — F1-macro {_pct(m.get('f1_macro'))}, "
            f"accuracy {_pct(m.get('accuracy'))}.\n\nLe choix est fait sur le score de **validation croisée**, "
            "jamais sur le jeu de test (pour éviter de « tricher »).")


def a_models_list(_q):
    reg = S.registry()
    rows = (reg.get("metrics") or {}).get("full", {}).get("binary", [])
    if not rows:
        return "Aucun modèle enregistré pour l'instant."
    lines = [f"- {r['model']} : F1 {_pct(r.get('f1'), 2)}" for r in rows]
    return (f"{len(rows)} classifieurs comparés (tâche binaire, profil complet) :\n" + "\n".join(lines)
            + "\n\nDétails, matrices de confusion et courbes ROC : page **Modèles & résultats**.")


def a_zero_r(_q):
    rows = (S.registry().get("metrics") or {}).get("full", {}).get("binary", [])
    z = next((r for r in rows if r["key"] == "zero_r"), None)
    acc = f" Ici il obtient une accuracy de {_pct(z['accuracy'])} mais un rappel d'attaque de 0 %." if z else ""
    return ("Zero-R est la **baseline** obligatoire : il prédit toujours la classe majoritaire (Normal)."
            + acc + " Il montre qu'une bonne accuracy ne suffit pas sur des classes déséquilibrées : "
            "il faut regarder le rappel et le F1 des attaques.")


def a_dataset(_q):
    o = S.overview()
    return (f"Jeu **UNSW-NB15** (UNSW Canberra, 2015) : {_n(o.get('raw_total'))} flux bruts répartis dans 4 CSV, "
            f"{o.get('n_raw_columns', 49)} colonnes. Après échantillonnage stratifié ({_n(o.get('sample_total'))} flux, "
            f"toutes les attaques rares conservées) et nettoyage : {_n(o.get('clean_total'))} flux, "
            f"split 80/20 stratifié ({_n(o.get('train_rows'))} train / {_n(o.get('test_rows'))} test). "
            f"Le modèle utilise {o.get('n_features', 39)} features.")


def a_cleaning(_q):
    c = S.overview().get("cleaning", {})
    return ("Nettoyage appliqué : valeurs manquantes de `ct_flw_http_mthd`, `is_ftp_login`, `ct_ftp_cmd` "
            f"(remplacées par 0 car absentes = pas de HTTP/FTP), {c.get('duplicates_removed', '?')} doublons exacts "
            f"supprimés, {c.get('conflicting_vectors', '?')} vecteurs identiques mais étiquetés différemment détectés, "
            "normalisation de `Backdoors` → `Backdoor`. Ensuite, dans le pipeline : log1p, filtre de corrélation, "
            "Z-score (StandardScaler) et One-Hot pour proto/state/service — ajusté sur le train uniquement.")


def a_stats(_q):
    e = S.analysis().get("eda", {})
    return ("Tests réalisés (page **Tests statistiques**) :\n"
            f"- **Shapiro-Wilk** (normalité) : {e.get('n_normal_rejected', '?')}/{e.get('n_tests_normality', '?')} "
            "variables non normales → on utilise des tests non paramétriques ;\n"
            f"- **Mann-Whitney U** (numérique vs normal/attaque) : {e.get('mw_significant', '?')}/{e.get('mw_total', '?')} significatives ;\n"
            f"- **Kruskal-Wallis** (numérique vs 10 catégories) : {e.get('kw_significant', '?')}/{e.get('kw_total', '?')} significatives ;\n"
            "- **Chi²** + V de Cramér (proto/state/service vs classe) ;\n"
            "- **Spearman** (corrélations, robustes aux distributions asymétriques).\n"
            "Toutes les p-valeurs sont corrigées par **Benjamini-Hochberg** (tests multiples).")


def a_importance(_q):
    df = S.table("feature_importance.csv")
    if not len(df):
        return "L'importance des features n'est pas encore calculée (notebook 06)."
    top = df.sort_values("mean_rank").head(5)["feature"].tolist()
    return ("Variables les plus importantes (rang moyen sur 5 méthodes : impureté RF, gain XGBoost, SHAP, "
            "permutation, information mutuelle) : " + ", ".join(f"`{f}`" for f in top)
            + ". Le TTL (`sttl`, `ct_state_ttl`) domine : c'est un artefact connu du banc d'essai UNSW-NB15, "
            "d'où le profil **portable** (sans TTL) proposé à côté.")


def a_portable(_q):
    b = _best("binary", "portable")
    return ("Deux profils de modèles : **complet** (39 features) et **portable** (sans les features TTL). "
            "Dans UNSW-NB15, le TTL trahit la machine attaquante du banc d'essai ; sur un autre réseau ce signal "
            "n'existe pas. Le profil portable est donc plus réaliste pour analyser vos propres PCAP"
            + (f" (meilleur : {b['name']}, F1 {_pct(b['f1'], 2)})." if b else "."))


def a_pcap(_q):
    return ("Page **Analyse PCAP** : déposez un fichier .pcap/.pcapng (ou cliquez sur une démo). L'extracteur "
            "(réimplémentation Argus + Bro-IDS de la thèse) reconstruit les flux bidirectionnels, calcule les 47 "
            "features UNSW-NB15 puis chaque flux est classé. Vous obtenez les alertes, la catégorie, la probabilité, "
            "l'explication d'un flux et un CSV téléchargeable. Taille max : 200 Mo.")


def a_predict(_q):
    return ("Page **Prédiction temps réel** : choisissez un exemple (Normal — HTTP, DoS, Worms…) ou modifiez les "
            "champs, puis lancez la prédiction. Vous obtenez : normal/attaque, la probabilité d'attaque, la catégorie "
            "la plus probable et les variables qui ont le plus pesé. Le seuil de décision est réglable.")


def a_unsup(_q):
    u = S.unsupervised()
    if not u:
        return "Les résultats non supervisés ne sont pas encore calculés (notebook 04)."
    comp = u.get("comparison") or []
    best = max(comp, key=lambda r: r.get("silhouette") or -1) if comp else {}
    return (f"Non supervisé : K-Means++ (méthode du coude → k={u.get('k_best', '?')}), K-Medoids PAM, AGNES "
            "(Ward/Complete/Average/Single), DIANA, DBSCAN, GMM, plus Isolation Forest et LOF pour les anomalies. "
            f"Meilleure silhouette : {best.get('algorithm', '—')} ({best.get('silhouette', 0):.3f}). "
            "Validation par Silhouette, Davies-Bouldin, Calinski-Harabasz et Rand Index vs les vraies catégories.")


def a_rules(_q):
    u = S.unsupervised()
    return (f"Règles d'association **Apriori** : {u.get('n_frequent_itemsets', '?')} itemsets fréquents, "
            f"{u.get('n_rules', '?')} règles. On garde surtout celles dont la conclusion est la classe "
            "(ex. « sttl élevé ∧ state=INT → attaque ») triées par confiance et lift.")


def a_tuning(_q):
    return ("Optimisation : **GridSearchCV / RandomizedSearchCV** avec validation croisée **stratifiée 5-fold** "
            "pour tous les modèles réglables (Zero-R exempté). Le prétraitement est DANS le pipeline, donc ré-ajusté "
            "à chaque fold (pas de fuite de données). Le meilleur modèle est choisi sur le score CV moyen.")


def a_metrics(_q):
    return ("Métriques utilisées : accuracy, précision, **rappel** (le plus important : rater une attaque coûte cher), "
            "F1 (attaque et macro), ROC-AUC, PR-AUC, MCC, taux de fausses alertes et matrices de confusion. "
            "Le F1-macro est privilégié en multi-classe car les classes sont très déséquilibrées.")


def a_tour(_q):
    return ("Pour relancer la **visite guidée**, cliquez sur « Visite guidée » en bas du menu à gauche. "
            "Elle présente chaque page en 2 minutes.")


def a_help(_q):
    return ("Je peux répondre sur : le jeu de données, le nettoyage, les tests statistiques, les modèles et le "
            "meilleur modèle, les métriques, l'importance des features, le non supervisé, les règles, l'analyse "
            "PCAP, ou expliquer une feature (`sttl`, `ct_srv_src`…) et une attaque (DoS, Worms…).")


def a_quality(_q):
    q = S.data_quality()
    d, c, o = q.get("duplicates", {}), q.get("conflicts", {}), q.get("overlap", {})
    return (f"Qualité des données (page **Qualité des données**) : {_n(d.get('extra_copies'))} copies exactes supprimées "
            f"sur {_n(d.get('rows'))} lignes ; {_n(c.get('n_rows'))} lignes ont des features identiques mais des catégories "
            f"différentes ({_n(c.get('n_groups'))} groupes, surtout DoS / Exploits / Analysis / Backdoor) : c'est la limite "
            f"du multi-classe. Contrôle de fuite : {_n(o.get('same_label'))} flux du test identiques (features + étiquette) "
            "à un flux du train, donc pas de fuite.")


def a_batch(_q):
    return ("Page **Prédiction par lot** : téléchargez le modèle de CSV, remplissez-le (ou exportez vos flux), puis déposez-le. "
            "Chaque ligne est classée ; si le fichier contient `label`/`attack_cat`, vous obtenez rappel, F1, matrice de "
            "confusion et la comparaison observé / prédit. Le CSV des prédictions est téléchargeable.")


def a_history(_q):
    st = __import__("src.db", fromlist=["stats"]).stats()
    return (f"La base SQLite contient {st['analyses']['n']} analyses de fichiers et {st['predictions']['n']} prédictions "
            "enregistrées. Page **Historique** : graphiques, filtres, export CSV ; sur la page Prédiction, le bouton "
            "« Enregistrer dans l'historique » ajoute une prédiction.")


def a_leakage(_q):
    nd = S.robustness().get("near_duplicates", {}) if hasattr(S, "robustness") else {}
    bias = (f" Biais restant : {_n(nd['n_seen'])} vecteurs du test existent aussi dans le train avec une **autre** étiquette "
            "(page **Robustesse & audits**, section 9).") if nd.get("n_seen") else ""
    return ("Fuite de données évitée : doublons (features + cible) supprimés **avant** le split, prétraitement ajusté sur le "
            "train uniquement (et ré-ajusté dans chaque pli de CV car il est dans le pipeline), identifiants (IP, ports, "
            "horodatages) exclus des features, choix du modèle sur la CV et non sur le test.") + bias


def a_team(_q):
    return ("Projet réalisé par l'équipe du mini-projet Data Mining 2026/2027. Conformément à la règle "
            "d'anonymat, seuls les codes étudiants sont utilisés (voir la page **Documentation**).")


INTENTS: list[tuple[list[str], Callable[[str], str]]] = [
    (["quel est le meilleur modèle", "meilleur classifieur", "quel modèle est utilisé", "modèle déployé",
      "performance du modèle", "score du modèle"], a_best_model),
    (["liste des modèles", "quels modèles avez-vous testé", "combien de modèles", "comparaison des modèles",
      "algorithmes utilisés"], a_models_list),
    (["c'est quoi zero-r", "baseline", "classifieur de référence", "zero r"], a_zero_r),
    (["quel dataset", "jeu de données", "combien de lignes", "unsw-nb15", "source des données",
      "combien de flux"], a_dataset),
    (["nettoyage des données", "valeurs manquantes", "doublons", "prétraitement", "normalisation",
      "encodage one-hot", "standardisation"], a_cleaning),
    (["tests statistiques", "shapiro", "mann-whitney", "chi2", "chi deux", "spearman", "kruskal",
      "benjamini-hochberg", "p-valeur"], a_stats),
    (["importance des features", "variables importantes", "quelle feature compte le plus", "shap",
      "permutation importance", "explicabilité"], a_importance),
    (["profil portable", "pourquoi sans ttl", "profil complet", "différence portable complet"], a_portable),
    (["analyser un pcap", "comment importer une capture", "fichier pcap", "wireshark", "capture réseau",
      "extraire les flux"], a_pcap),
    (["comment faire une prédiction", "prédire un flux", "formulaire de prédiction", "tester un flux",
      "probabilité d'attaque"], a_predict),
    (["clustering", "non supervisé", "k-means", "kmeans", "dbscan", "agnes", "diana", "silhouette",
      "détection d'anomalies"], a_unsup),
    (["règles d'association", "apriori", "lift", "confiance des règles"], a_rules),
    (["gridsearch", "optimisation des hyperparamètres", "validation croisée", "cross validation", "tuning"],
     a_tuning),
    (["quelles métriques", "rappel", "précision", "f1 score", "roc auc", "matrice de confusion",
      "faux positifs"], a_metrics),
    (["visite guidée", "démo", "tutoriel", "revoir la présentation"], a_tour),
    (["aide", "que peux-tu faire", "bonjour", "salut", "help"], a_help),
    (["qui a fait le projet", "équipe", "auteurs", "membres"], a_team),
    (["qualité des données", "étiquettes contradictoires", "conflits d'étiquettes", "bruit d'étiquetage",
      "valeurs extrêmes", "outliers"], a_quality),
    (["prédiction par lot", "importer un csv", "fichier csv", "batch", "plusieurs flux"], a_batch),
    (["historique", "base de données", "sqlite", "enregistrer une prédiction"], a_history),
    (["fuite de données", "data leakage", "leakage", "sur-apprentissage test"], a_leakage),
]


STOPWORDS = {"est", "quoi", "quel", "quels", "quelle", "quelles", "les", "des", "une", "dans", "pour", "avec",
             "sur", "que", "qui", "comment", "pourquoi", "avez", "vous", "votre", "faire", "fait", "cest", "moi",
             "parle", "explique", "the", "what", "how", "est-ce", "sont", "ces", "cette", "ici", "elle", "il", "de", "du", "la", "le", "un",
             "et", "au", "en", "je", "tu", "on", "ce", "se", "ne", "pas", "me", "te", "y", "a"}


def _stems(text: str) -> list[str]:
    """Mots normalisés (sans accents), mots vides retirés, tronqués à 5 lettres (racine grossière)."""
    import unicodedata
    t = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)?", t.replace("'", " "))
    return [w.replace("-", "")[:5] for w in words if len(w) >= 2 and w not in STOPWORDS]


@lru_cache(maxsize=1)
def _index():
    examples, owners = [], []
    for i, (qs, _) in enumerate(INTENTS):
        for q in qs:
            examples.append(q)
            owners.append(i)
    vec = TfidfVectorizer(analyzer=_stems)
    mat = vec.fit_transform(examples)
    return vec, mat, owners


def _feature_answer(q: str) -> str | None:
    tokens = set(re.findall(r"[a-z_]{3,}", q.lower()))
    feats = [f for f in C.FEATURE_DESCRIPTIONS if f in tokens]
    if not feats:
        return None
    f = max(feats, key=len)
    desc = C.FEATURE_DESCRIPTIONS.get(f, "")
    out = f"`{f}` : {desc}."
    imp = S.table("feature_importance.csv")
    if len(imp) and f in set(imp["feature"]):
        rank = int(imp.sort_values("mean_rank").reset_index(drop=True).query("feature == @f").index[0]) + 1
        out += f" Rang d'importance moyen : {rank}/{len(imp)}."
    mw = S.table("stat_mann_whitney.csv")
    if len(mw) and "feature" in mw and f in set(mw["feature"]):
        row = mw[mw["feature"] == f].iloc[0]
        r = row.get("rank_biserial_r")
        if r is not None:
            out += (f" Effet Mann-Whitney (r rang-bisérial) = {r:.2f} : "
                    + ("plus élevé" if r > 0 else "plus faible") + " pour les attaques.")
    if f not in C.FEATURES:
        out += " (Cette colonne n'est pas utilisée par le modèle : identifiant ou bruit.)"
    return out


def _category_answer(q: str) -> str | None:
    ql = q.lower()
    for cat, txt in CATEGORY_HELP.items():
        if re.search(rf"\b{cat.lower()}s?\b", ql):
            n = (S.overview().get("raw_counts") or {}).get(cat)
            return f"**{cat}** : {txt}" + (f" ({_n(n)} flux dans le jeu complet UNSW-NB15.)" if n else "")
    return None


def offline_answer(question: str, page: str | None = None) -> dict:
    q = (question or "").strip()
    if not q:
        return {"answer": a_help(q), "mode": "offline", "intent": "help"}
    for fn, kind in ((_feature_answer, "feature"), (_category_answer, "category")):
        ans = fn(q)
        if ans:
            return {"answer": ans, "mode": "offline", "intent": kind}
    if re.search(r"(cette page|ici|où suis-je|que montre)", q.lower()) and page in PAGE_HELP:
        return {"answer": "Vous êtes sur " + PAGE_HELP[page], "mode": "offline", "intent": "page"}
    vec, mat, owners = _index()
    sims = cosine_similarity(vec.transform([q]), mat)[0]
    best = int(sims.argmax())
    if sims[best] < MIN_SCORE:
        near, seen = [], set()
        for i in sims.argsort()[::-1]:
            if sims[i] <= 0 or len(near) == 3:
                break
            if owners[i] not in seen:             # une proposition par sujet
                seen.add(owners[i])
                near.append(INTENTS[owners[i]][0][0])
        lead = "Vouliez-vous dire : " + " ; ".join(f"« {x} »" for x in near) + " ?\n\n" if near else ""
        return {"answer": "Je n'ai pas bien compris. " + lead + a_help(q), "mode": "offline", "intent": "unknown",
                "score": float(sims[best]), "did_you_mean": near}
    fn = INTENTS[owners[best]][1]
    return {"answer": fn(q), "mode": "offline", "intent": fn.__name__[2:], "score": float(sims[best])}


# --------------------------------------------------------------------- mode LLM
def llm_provider() -> str | None:
    """Fournisseur LLM utilisable : 'groq' (par défaut), 'anthropic', ou None (hors-ligne)."""
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            import anthropic  # noqa: F401
        except ImportError:
            return None
        return "anthropic"
    return None


def llm_available() -> bool:
    return llm_provider() is not None


def llm_model() -> str | None:
    return {"groq": GROQ_MODEL, "anthropic": ANTHROPIC_MODEL}.get(llm_provider())


@lru_cache(maxsize=1)
def _context() -> str:
    """Résumé factuel du projet, construit à partir des artefacts (pas d'invention)."""
    parts = [a_dataset(""), a_cleaning(""), a_stats(""), a_best_model(""), a_models_list(""),
             a_importance(""), a_portable(""), a_unsup(""), a_tuning("")]
    pages = "\n".join(f"- {k} : {v}" for k, v in PAGE_HELP.items())
    cats = "\n".join(f"- {k} : {v}" for k, v in CATEGORY_HELP.items())
    return "\n\n".join(parts) + "\n\nPages de l'application :\n" + pages + "\n\nCatégories :\n" + cats


SYSTEM_PROMPT = (
    "Tu es l'assistant d'une application pédagogique de détection d'intrusions réseau (NIDS) entraînée sur "
    "UNSW-NB15. Réponds en français, en 2 à 6 phrases, pour un étudiant débutant. Appuie-toi uniquement sur le "
    "CONTEXTE fourni pour les chiffres ; si une information n'y est pas, dis-le au lieu d'inventer. Tu n'es pas "
    "le modèle de détection : ne donne jamais toi-même un verdict normal/attaque sur un flux, renvoie vers la "
    "page Prédiction ou Analyse PCAP. N'écris jamais de noms d'étudiants (seulement des codes).\n\nCONTEXTE :\n"
)


def _messages(question: str, history: list[dict] | None, page: str | None) -> list[dict]:
    msgs = []
    for h in (history or [])[-6:]:
        if h.get("role") in ("user", "assistant") and h.get("content"):
            msgs.append({"role": h["role"], "content": str(h["content"])[:2000]})
    while msgs and msgs[0]["role"] != "user":
        msgs.pop(0)
    msgs.append({"role": "user", "content": f"[page actuelle : {page or 'inconnue'}] {question}"[:2000]})
    return msgs


def groq_answer(question: str, history: list[dict] | None = None, page: str | None = None) -> dict:
    payload = {
        "model": GROQ_MODEL,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT + _context()}] + _messages(question, history, page),
        "max_tokens": 1024,
        "temperature": 0.3,
    }
    req = urllib.request.Request(GROQ_URL, data=json.dumps(payload).encode("utf-8"), method="POST", headers={
        "Authorization": f"Bearer {os.environ['GROQ_API_KEY']}",
        "Content-Type": "application/json", "User-Agent": "nids-unsw-nb15"})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            data = json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"Groq HTTP {e.code}") from e
    text = (data.get("choices") or [{}])[0].get("message", {}).get("content") or ""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    if not text:
        raise RuntimeError("réponse vide")
    return {"answer": text, "mode": "llm", "intent": "llm", "provider": "groq"}


def anthropic_answer(question: str, history: list[dict] | None = None, page: str | None = None) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    msgs = _messages(question, history, page)
    resp = client.beta.messages.create(
        model=ANTHROPIC_MODEL,
        max_tokens=1024,
        system=[{"type": "text", "text": SYSTEM_PROMPT + _context(), "cache_control": {"type": "ephemeral"}}],
        output_config={"effort": "low"},
        betas=["server-side-fallback-2026-07-01"],
        fallbacks="default",
        messages=msgs,
    )
    if resp.stop_reason == "refusal":
        raise RuntimeError("refus du modèle")
    text = "".join(b.text for b in resp.content if b.type == "text").strip()
    if not text:
        raise RuntimeError("réponse vide")
    return {"answer": text, "mode": "llm", "intent": "llm", "provider": "anthropic"}


def llm_answer(question: str, history: list[dict] | None = None, page: str | None = None) -> dict:
    if llm_provider() == "groq":
        return groq_answer(question, history, page)
    return anthropic_answer(question, history, page)


# « ce flux est une attaque », « votre trafic semble normal »… : verdict que l'assistant n'a pas le droit de rendre
_VERDICT = re.compile(r"\b(?:ce|votre|le) (?:flux|trafic|paquet) (?:est|semble|paraît|serait)(?: \w+)? "
                      r"(?:une? |du |de l')?(?:attaque|intrusion|malveillant|normal|légitime|bénin)", re.I)
NO_VERDICT = ("Je ne peux pas dire si un flux est une attaque : seuls les modèles de l'application le font. Utilisez la page "
              "**Prédiction temps réel** (un flux) ou **Analyse PCAP** (une capture).")


def gives_verdict(text: str) -> bool:
    return bool(_VERDICT.search(text))


def answer(question: str, history: list[dict] | None = None, page: str | None = None,
           mode: str = "auto") -> dict:
    """Point d'entrée : LLM si disponible (et demandé), sinon hors-ligne."""
    if mode != "offline" and llm_available():
        try:
            out = llm_answer(question, history, page)
            if gives_verdict(out["answer"]):
                out.update(answer=NO_VERDICT, intent="verdict_blocked")
            return out
        except Exception as e:  # noqa: BLE001 — repli silencieux sur le mode hors-ligne
            out = offline_answer(question, page)
            out["llm_error"] = type(e).__name__
            return out
    return offline_answer(question, page)


def suggestions(page: str | None = None) -> list[str]:
    by_page = {
        "eda": ["Quelles valeurs manquantes ?", "C'est quoi sttl ?"],
        "stats": ["Pourquoi Mann-Whitney ?", "C'est quoi Benjamini-Hochberg ?"],
        "models": ["Quel est le meilleur modèle ?", "C'est quoi Zero-R ?"],
        "importance": ["Quelles variables sont importantes ?", "Pourquoi un profil portable ?"],
        "predict": ["Comment faire une prédiction ?", "C'est quoi une attaque Worms ?"],
        "pcap": ["Comment analyser un PCAP ?", "Pourquoi un profil portable ?"],
        "clustering": ["Quels algorithmes de clustering ?", "C'est quoi la silhouette ?"],
        "rules": ["C'est quoi Apriori ?"],
        "quality": ["Qu'est-ce que les étiquettes contradictoires ?", "Y a-t-il une fuite de données ?"],
        "batch": ["Comment préparer le fichier CSV ?"],
        "history": ["Que contient la base de données ?"],
    }
    base = ["Quel est le meilleur modèle ?", "Quels tests statistiques ?", "Comment analyser un PCAP ?"]
    return (by_page.get(page or "", []) + base)[:4]
