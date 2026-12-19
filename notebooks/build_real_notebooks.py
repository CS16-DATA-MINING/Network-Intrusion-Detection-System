"""Génère les notebooks 08 et 09 (partie « Trafic réel »). Usage : python notebooks/build_real_notebooks.py"""
from build_notebooks import SETUP, code, md, save

nb08 = [
    md("""
# 08 — Trafic réel : construction du jeu de données

**Pourquoi cette partie ?** Les modèles UNSW-NB15 obtiennent F1 ≈ 0,99 sur leur jeu de test, mais ne se transposent pas à de
vraies captures : sur quatre exercices de 2024, le modèle complet ne signale rien et le modèle portable signale presque tout.

**Ce qui change :**

| | UNSW-NB15 | Trafic réel |
|---|---|---|
| Source | banc de test IXIA (2015) | captures d'utilisateurs et de machines infectées (2009-2026) |
| Unité | un flux | une **conversation** : une machine et un serveur externe, par tranches de 30 min |
| Variables | 47 colonnes Argus / Bro | comportement, DNS, TLS, HTTP |
| Découpage | aléatoire stratifié | **par capture et par date** |

Télécharger puis construire : `python scripts/download_real_traffic.py`, `python -m src.real.build`.
Les captures contiennent de vrais malwares : elles restent hors de Git, et les captures malveillantes du CTU et des exercices restent dans des zips chiffrés.
"""),
    code(SETUP),
    code("""
from src.real import sessions as S, models as M
from src.real.build import OUT_DIR
D = {k: pd.read_csv(OUT_DIR / f'{k}.csv', low_memory=False) for k in ('train', 'test', 'external')}
meta = json.loads((OUT_DIR / 'metadata.json').read_text(encoding='utf-8'))
display(pd.DataFrame([{'jeu': k, 'source': s, **v} for k in D for s, v in meta[k]['by_source'].items()]))
print({k: v for k, v in meta.items() if not isinstance(v, dict)})
"""),
    md("""
## 1. Étiquettes

- **Utilisateurs sains** (CTU Normal) : normal.
- **Machines infectées** (CTU Malware, captures 2014-2015) : malveillant, sauf les serveurs vus aussi chez des utilisateurs
  sains et les domaines du top 1 000 mondial, qui sont ambigus et **écartés**.
- **Infections de 2018 à 2026** (pages de malware-traffic-analysis.net) : malveillant si l'auteur cite le serveur ; le reste est écarté.
- **Exercices d'entreprise** : malveillant si le serveur est cité par le corrigé officiel, normal sinon. Seule source où les
  deux classes viennent du **même réseau** : c'est sur elle que les modèles sont comparés.

**Limite :** un corrigé ne cite pas toujours tous les serveurs malveillants. Une partie des « normaux » est donc mal étiquetée.

## 2. Contrôle des fuites
"""),
    code("""
bad = set(D['train'].query('label == 1').dstip)
for k in ('test', 'external'):
    print(k, '| captures communes avec le train :', len(set(D['train'].capture) & set(D[k].capture)),
          '| serveurs malveillants déjà vus :', len(bad & set(D[k].query('label == 1').dstip)))
"""),
    md("## 3. Variables : qu'est-ce qui distingue une conversation malveillante ?\n\nUniquement sur les exercices **d'entraînement**, où le réseau est le même pour les deux classes."),
    code("""
ex = D['train'].query("source == 'exercises'")
g = ex.groupby('label')[S.FEATURES].median().T.rename(columns={0: 'normal (médiane)', 1: 'malveillant (médiane)'})
from sklearn.metrics import roc_auc_score
def auc(f):
    v = ex[[f, 'label']].dropna()
    return roc_auc_score(v.label, v[f]) if v.label.nunique() == 2 else np.nan
g['AUC'] = [auc(f) for f in g.index]
g['séparation'] = (g.AUC - .5).abs() * 2
g['couverture'] = ex[S.FEATURES].notna().mean()
g.insert(0, 'description', [S.DESCRIPTIONS[f] for f in g.index])
display(g.sort_values('séparation', ascending=False).head(15).round(3))
"""),
    code("""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
for ax, (f, t) in zip(axes, [('dom_rank', 'Rang de popularité du domaine (log10)'), ('tls_ext', "Nombre d'extensions TLS"), ('out_pkt_mean', 'Taille moyenne des segments envoyés')]):
    for l, n, c in ((0, 'normal', V.SERIES[0]), (1, 'malveillant', V.SERIES[1])):
        v = ex.loc[ex.label == l, f].dropna()
        ax.hist(v, bins=25, weights=np.ones(len(v)) / len(v), alpha=.6, label=n, color=c)
    ax.set_title(t, fontsize=10); ax.set_ylabel('part des conversations')
axes[0].legend(); fig.tight_layout(); V.save(fig, '08_real_features'); plt.show()
"""),
]

nb09 = [
    md("""
# 09 — Trafic réel : entraînement et évaluation

Modèles : **SVM, K-NN, XGBoost, AdaBoost, Random Forest et trois arbres binaires** (CART Gini, CART entropie, arbre court).

**Protocole**
1. Validation croisée à 5 plis **par capture**.
2. Score de sélection : précision moyenne (PR-AUC) sur les seuls exercices.
3. Seuil choisi sur les prédictions hors-pli : jamais sur un jeu de test.
4. Évaluation sur les exercices 2025-2026, quatre exercices externes de 2024, des infections de 2024-2026, puis d'autres sources.

**Données d'entraînement :** exercices, infections de 2018-2023 et utilisateurs sains. Les malwares de 2009-2017 sont écartés : en
validation croisée, la précision moyenne est meilleure sans eux (XGBoost 0,76 → 0,80 ; Random Forest 0,58 → 0,81).

L'entraînement est dans `src/real/train.py` (`python -m src.real.train`) ; ce notebook le lance si les résultats manquent.
"""),
    code(SETUP),
    code("""
from src.real import models as M, train as T
if not T.REPORT.exists():
    T.main()
R = json.loads(T.REPORT.read_text(encoding='utf-8'))
def tab(view):
    rows = []
    for k, m in R['models'].items():
        x = (m['cv'] if view == 'cv' else m['eval'][view])['balanced']
        rows.append({'modèle': m['name'] + (' ★' if k == R['best'] else ''), 'PR-AUC': x.get('pr_auc'), 'F1': x['f1'], 'IC 95 %': '{:.2f} – {:.2f}'.format(*x['ci']['f1']),
                     'précision': x['precision'], 'rappel': x['recall'], 'FPR': x['fpr'], 'captures repérées': f"{x['infected_found']}/{x['infected']}"})
    x = R['rule'][view]
    rows.append({'modèle': 'Règle : domaine peu connu', 'PR-AUC': x.get('pr_auc'), 'F1': x['f1'], 'IC 95 %': '{:.2f} – {:.2f}'.format(*x['ci']['f1']),
                 'précision': x['precision'], 'rappel': x['recall'], 'FPR': x['fpr'], 'captures repérées': f"{x['infected_found']}/{x['infected']}"})
    return pd.DataFrame(rows).sort_values('PR-AUC', ascending=False).round(3)
display(pd.DataFrame([{'modèle': m['name'], **m['params']} for m in R['models'].values()]).fillna('—').T)
"""),
    md("## 1. Validation croisée (choix du modèle)"),
    code("display(tab('cv'))"),
    md("## 2. Exercices récents (2025-2026)"),
    code("display(tab('exercises_2025_2026'))"),
    md("## 3. Exercices externes de 2024, étiquetés à la main"),
    code("display(tab('external_2024'))"),
    md("## 4. Infections de 2024 à 2026\n\nToutes les conversations sont malveillantes : seul le **rappel** a un sens."),
    code("display(tab('infections_2024_2026').drop(columns=['PR-AUC', 'F1', 'IC 95 %', 'précision', 'FPR']).sort_values('rappel', ascending=False))"),
    md("## 5. Autres sources\n\nMalwares de 2015 à 2018, époque exclue de l'entraînement, et utilisateurs sains de 2017-2018. Les deux classes viennent de réseaux différents : ses scores ne doivent pas être mis en avant."),
    code("display(tab('other_sources'))"),
    md("## 6. Anciens modèles UNSW-NB15 sur les mêmes conversations\n\nUne conversation est signalée si au moins un de ses flux l'est."),
    code("""
rows = [{'modèle': f"UNSW {p} : {x['name']}", **{k: x[k] for k in ('tp', 'fp', 'fn', 'tn', 'precision', 'recall', 'fpr')}} for p, x in R['unsw_baseline'].items()]
rows += [{'modèle': 'Trafic réel : ' + m['name'], **{k: m['eval']['external_2024']['balanced'][k] for k in ('tp', 'fp', 'fn', 'tn', 'precision', 'recall', 'fpr')}} for m in R['models'].values()]
cmp = pd.DataFrame(rows); display(cmp.round(3))
fig, ax = plt.subplots(figsize=(8, 4.6))
old = cmp['modèle'].str.startswith('UNSW')
ax.scatter(cmp.fpr[old], cmp.recall[old], s=70, color=V.SERIES[1], label='UNSW-NB15'); ax.scatter(cmp.fpr[~old], cmp.recall[~old], s=70, color=V.SERIES[0], label='trafic réel')
ax.set_xlabel('Trafic normal signalé à tort'); ax.set_ylabel('Conversations malveillantes trouvées'); ax.set_xlim(-.03, 1); ax.set_ylim(-.05, 1.02); ax.legend(loc='lower right')
ax.set_title('Exercices externes de 2024 (idéal : en haut à gauche)'); V.save(fig, '09_real_vs_unsw'); plt.show()
"""),
    md("## 7. Qu'est-ce que le modèle utilise ?\n\nImportance par permutation sur un pli non appris, puis ablation par groupe de variables (validation croisée)."),
    code("""
from src.real.sessions import DESCRIPTIONS
im = pd.DataFrame(R['importance']).head(12)
fig, ax = plt.subplots(figsize=(9, 4.4)); ax.barh([DESCRIPTIONS[f] for f in im.feature][::-1], im['drop'][::-1], color=V.SERIES[2])
ax.set_xlabel('Perte de PR-AUC quand la variable est mélangée'); V.save(fig, '09_real_importance'); plt.show()
ab = pd.DataFrame(R['ablation']); ab['écart'] = ab.cv_ap - R['models'][R['best']]['cv_ap']; display(ab.round(3))
"""),
    md("## 8. Un arbre binaire lisible"),
    code("print(R['small_tree'])"),
    md("""
## 9. Lecture des résultats

- **Progrès net sur les fausses alertes.** Sur les mêmes conversations de 2024, le modèle UNSW portable signale presque tout le
  trafic normal ; les nouveaux modèles en signalent moins de 5 %.
- **Détection partielle.** Une part importante des conversations malveillantes échappe au modèle retenu. L'absence d'alerte ne
  prouve pas qu'une machine est saine.
- **La popularité du domaine est la variable dominante.** La règle simple fait à peu près jeu égal avec le modèle retenu sur les deux petits tests ; l'apport
  du modèle apparaît en validation croisée, où la règle produit beaucoup plus de fausses alertes.
- **Petits échantillons.** Les tests de 2024 et de 2025-2026 comptent peu de conversations malveillantes : les intervalles sont
  larges, et le classement des modèles y est incertain. Le modèle retenu reste celui de la validation croisée.
- **Ablation :** le groupe dont le retrait coûte le plus est le DNS, donc la popularité et la forme du domaine.
- **Étiquettes :** certaines « fausses alertes » sont peut-être de vraies détections. Dans la capture FormBook du 2026-08-09, le corrigé
  annonce d'autres alertes sans en donner les adresses. Les étiquettes n'ont pas été modifiées après coup.
- **Machines saines :** les exercices de test n'en contiennent qu'une ; les fausses alertes y sont surtout mesurées sur le trafic
  normal de machines infectées.
- **Hors périmètre :** scans, déni de service, attaques venant d'Internet et mouvements internes.
"""),
]

if __name__ == "__main__":
    save("08_trafic_reel_donnees.ipynb", nb08)
    save("09_trafic_reel_modeles.ipynb", nb09)
