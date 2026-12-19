# Évaluation des modèles sur du trafic malveillant récent (malware-traffic-analysis.net)

Généré par `python scripts/eval_mta.py` le 2026-12-18. Évaluation seulement : aucun modèle n'a été modifié. Pipeline identique à l'application : `src.pcap.pcap_to_flows` (47 colonnes UNSW-NB15), puis `src.models.predict_proba_frame` ; seuil 0,5.

## Synthèse

Vérité terrain par flux construite à partir des 4 corrigés officiels (règle en section 1). Tableau : matrices de confusion **additionnées** sur les 4 exercices, classe positive = malveillant, seuil 0,5.

| profil | modèle | VP | FP | FN | VN | précision | rappel | f1 | FPR | C2 signalé |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | Zero-R (baseline) | 0 | 0 | 413 | 1871 | — | 0.000 | 0.000 | 0.000 | 0/4 |
| full | K-NN | 112 | 527 | 301 | 1344 | 0.175 | 0.271 | 0.213 | 0.282 | 4/4 |
| full | Arbre de décision (CART) | 0 | 5 | 413 | 1866 | 0.000 | 0.000 | 0.000 | 0.003 | 0/4 |
| full | Random Forest | 20 | 154 | 393 | 1717 | 0.115 | 0.048 | 0.068 | 0.082 | 1/4 |
| full | Naïve Bayes gaussien | 11 | 319 | 402 | 1552 | 0.033 | 0.027 | 0.030 | 0.170 | 2/4 |
| full | Naïve Bayes de Bernoulli | 401 | 1196 | 12 | 675 | 0.251 | 0.971 | 0.399 | 0.639 | 4/4 |
| full | Naïve Bayes multinomial | 60 | 338 | 353 | 1533 | 0.151 | 0.145 | 0.148 | 0.181 | 3/4 |
| full | SVM (SVC) ★ | 0 | 0 | 413 | 1871 | — | 0.000 | 0.000 | 0.000 | 0/4 |
| full | Régression logistique | 8 | 1043 | 405 | 828 | 0.008 | 0.019 | 0.011 | 0.557 | 2/4 |
| full | Analyse discriminante linéaire | 3 | 817 | 410 | 1054 | 0.004 | 0.007 | 0.005 | 0.437 | 2/4 |
| full | Extra Trees | 3 | 5 | 410 | 1866 | 0.375 | 0.007 | 0.014 | 0.003 | 1/4 |
| full | AdaBoost | 6 | 673 | 407 | 1198 | 0.009 | 0.015 | 0.011 | 0.360 | 2/4 |
| full | Gradient Boosting (histogrammes) | 0 | 5 | 413 | 1866 | 0.000 | 0.000 | 0.000 | 0.003 | 0/4 |
| full | XGBoost | 0 | 2 | 413 | 1869 | 0.000 | 0.000 | 0.000 | 0.001 | 0/4 |
| full | Vote souple (RF+ET+XGB) | 0 | 0 | 413 | 1871 | — | 0.000 | 0.000 | 0.000 | 0/4 |
| full | Stacking (RF+ET+XGB → LR) | 0 | 0 | 413 | 1871 | — | 0.000 | 0.000 | 0.000 | 0/4 |
| portable | Zero-R (baseline) | 0 | 0 | 413 | 1871 | — | 0.000 | 0.000 | 0.000 | 0/4 |
| portable | K-NN | 369 | 1160 | 44 | 711 | 0.241 | 0.893 | 0.380 | 0.620 | 4/4 |
| portable | Arbre de décision (CART) | 357 | 938 | 56 | 933 | 0.276 | 0.864 | 0.418 | 0.501 | 4/4 |
| portable | Random Forest ★ | 266 | 900 | 147 | 971 | 0.228 | 0.644 | 0.337 | 0.481 | 4/4 |
| portable | Naïve Bayes gaussien | 406 | 1724 | 7 | 147 | 0.191 | 0.983 | 0.319 | 0.921 | 4/4 |
| portable | XGBoost | 82 | 1135 | 331 | 736 | 0.067 | 0.199 | 0.101 | 0.607 | 4/4 |


**Conclusions**

1. **Le modèle déployé du profil complet (SVM (SVC)) ne détecte rien** : rappel 0.0%, C2 signalé dans 0/4 exercices. 8 modèles complets sur 16 signalent moins de 1 % des flux. Cause la plus probable : un artefact du banc de test, pas l'âge des données. Ces modèles reposent sur le TTL (une seule règle `ct_state_ttl > 0` atteignait F1 = 0,98 sur UNSW-NB15) ; les attaquants du banc émettaient avec un TTL de 254 ou 62, alors que les postes Windows émettent avec 128 (déjà le cas en 2015).
2. **Le modèle déployé du profil portable (Random Forest) détecte davantage mais alerte sur tout** : rappel 64.4%, précision 22.8%, 48.1% du trafic normal signalé. Sans le TTL, le modèle classe comme attaque une grande partie du trafic TLS ordinaire d'un poste Windows.
3. **Meilleur F1 cumulé : Arbre de décision (CART) (portable)**, F1 = 0.418 (précision 27.6%, rappel 86.4%, FPR 50.1%). Aucun modèle ne combine un rappel utile et moins de 5 % de fausses alertes : ceux sous 5 % de FPR ont un rappel maximal de 0.7%.
4. **Le trafic est hors du domaine d'entraînement** : 79% à 90% des features ont un PSI > 0,25 dans chaque exercice (TTL, compteurs `ct_*`, `sload`, `sloss`/`dloss`). Aucune valeur catégorielle inconnue après nettoyage : le problème vient des distributions, pas du format.
5. **Corpus de 75 captures d'infection** (sans étiquette par flux) : part moyenne de flux signalés `full_svm` 0.7%, `full_xgboost` 1.3%, `portable_random_forest` 61.7%, `portable_xgboost` 66.5%. Sur les 17 captures de scans de serveur : `full_svm` 0.2%, `full_xgboost` 0.0%, `portable_random_forest` 6.7%, `portable_xgboost` 14.7%. Le même contraste (complet muet, portable bavard) se retrouve sur toutes les familles ; aucun TTL 62/254 n'apparaît dans le corpus (0.0% des flux).

En bref : les scores obtenus sur UNSW-NB15 (F1 ≈ 0,99) ne se transposent pas à du trafic réel capturé hors du banc de test. Un test sur des captures de 2014-2015 permettrait de séparer l'effet du banc de celui de l'époque. Voir les recommandations en section 4.

## 1. Exercices avec corrigé (vérité terrain par flux)

Règle : **malveillant** = flux entre l'IP victime et une IP/port IOC du corrigé, ou une IP résolue (réponses DNS de la capture) d'un domaine IOC sur les ports 80/443 ; **suspect** = flux vers les domaines « probables/suspects » (exclus des métriques) ; **normal** = le reste.

| exercice | malware | flux | malveillants | suspects | normaux | IP IOC vues | alertes Suricata |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 2024-11-26 Nemotodes | NetSupport RAT (via SmartApeSG) | 591 | 14 | 0 | 577 | 193.42.38.139, 194.180.191.164, 194.180.191.64, 213.246.109.5 | 19 |
| 2024-09-04 Big Fish | Koi Stealer | 525 | 87 | 0 | 438 | 79.124.78.197 | 12 |
| 2024-08-15 WarmCookie | WarmCookie | 892 | 310 | 0 | 582 | 104.21.55.70, 172.67.170.159, 172.67.170.169, 72.5.43.29 | 13 |
| 2024-07-30 You dirty rat | STRRAT | 281 | 2 | 5 | 274 | 141.98.10.69, 141.98.10.79, 208.95.112.1 | pas de fichier |


**Contrôles de la vérité terrain**

Adresses IOC ajoutées après lecture des captures (les adresses du tableau initial sont conservées) :

- 2024-11-26 : 194.180.191.64:443 — adresse réellement contactée dans la capture et alertée par Suricata (le corrigé cite .164 et .64)
- 2024-08-15 : 172.67.170.159:443 — réponse DNS de business.checkfedexexp.com dans la capture (le corrigé écrit .169)
- 2024-07-30 : 141.98.10.79:12132 — seul serveur contacté sur le port 12132 dans la capture (le corrigé écrit .69)

- **2024-11-26** : victime présente dans la capture : oui ; DNS : modandcrackedapk.com → 193.42.38.139; classicgrand.com → 213.246.109.5 ; éléments absents du texte du corrigé PDF : aucun ; IP externes alertées par Suricata hors IOC : 10.11.26.3, 104.117.247.184, 104.26.1.231, 4.149.227.78.
- **2024-09-04** : victime présente dans la capture : oui ; DNS : www.bellantonicioccolato.it → non résolu ; éléments absents du texte du corrigé PDF : aucun ; IP externes alertées par Suricata hors IOC : 172.17.0.17, 23.220.251.149.
- **2024-08-15** : victime présente dans la capture : oui ; DNS : quote.checkfedexexp.com → 104.21.55.70, 172.67.170.159; business.checkfedexexp.com → 104.21.55.70, 172.67.170.159 ; éléments absents du texte du corrigé PDF : 172.67.170.159 ; IP externes alertées par Suricata hors IOC : 10.8.15.4, 23.205.110.48, 23.33.138.184.
- **2024-07-30** : victime présente dans la capture : oui ; DNS : ip-api.com → 208.95.112.1; github.com → 140.82.113.3; objects.githubusercontent.com → 185.199.108.133, 185.199.109.133, 185.199.110.133, 185.199.111.133; repo1.maven.org → 199.232.192.209, 199.232.196.209 ; éléments absents du texte du corrigé PDF : 141.98.10.79.

### 2024-11-26 — Nemotodes (NetSupport RAT (via SmartApeSG))

Victime 10.11.26.183 (DESKTOP-B8TQK49), infection vers 04:50 UTC ; premier flux de la capture : 2024-11-26 04:49:38 UTC.

| profil | modèle | VP | FP | FN | VN | précision | rappel | f1 | FPR (normal) | victime signalée | C2 signalé | 1re alerte C2 (UTC) | 1re vraie alerte (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | Zero-R (baseline) | 0 | 0 | 14 | 577 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | K-NN | 4 | 183 | 10 | 394 | 0.021 | 0.286 | 0.040 | 0.317 | oui | oui | 2024-11-26 04:50:45 | 2024-11-26 04:50:45 |
| full | Arbre de décision (CART) | 0 | 2 | 14 | 575 | 0.000 | 0.000 | 0.000 | 0.003 | oui | non | — | — |
| full | Random Forest | 0 | 21 | 14 | 556 | 0.000 | 0.000 | 0.000 | 0.036 | oui | non | — | — |
| full | Naïve Bayes gaussien | 10 | 78 | 4 | 499 | 0.114 | 0.714 | 0.196 | 0.135 | oui | oui | 2024-11-26 04:50:11 | 2024-11-26 04:50:11 |
| full | Naïve Bayes de Bernoulli | 12 | 326 | 2 | 251 | 0.036 | 0.857 | 0.068 | 0.565 | oui | oui | 2024-11-26 04:50:11 | 2024-11-26 04:50:11 |
| full | Naïve Bayes multinomial | 14 | 83 | 0 | 494 | 0.144 | 1.000 | 0.252 | 0.144 | oui | oui | 2024-11-26 04:50:11 | 2024-11-26 04:50:11 |
| full | SVM (SVC) ★ | 0 | 0 | 14 | 577 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Régression logistique | 6 | 392 | 8 | 185 | 0.015 | 0.429 | 0.029 | 0.679 | oui | oui | 2024-11-26 04:50:11 | 2024-11-26 04:50:11 |
| full | Analyse discriminante linéaire | 1 | 232 | 13 | 345 | 0.004 | 0.071 | 0.008 | 0.402 | oui | oui | 2024-11-26 05:01:48 | 2024-11-26 05:01:48 |
| full | Extra Trees | 0 | 2 | 14 | 575 | 0.000 | 0.000 | 0.000 | 0.003 | oui | non | — | — |
| full | AdaBoost | 3 | 223 | 11 | 354 | 0.013 | 0.214 | 0.025 | 0.386 | oui | oui | 2024-11-26 04:50:16 | 2024-11-26 04:50:16 |
| full | Gradient Boosting (histogrammes) | 0 | 2 | 14 | 575 | 0.000 | 0.000 | 0.000 | 0.003 | oui | non | — | — |
| full | XGBoost | 0 | 1 | 14 | 576 | 0.000 | 0.000 | 0.000 | 0.002 | oui | non | — | — |
| full | Vote souple (RF+ET+XGB) | 0 | 0 | 14 | 577 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Stacking (RF+ET+XGB → LR) | 0 | 0 | 14 | 577 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| portable | Zero-R (baseline) | 0 | 0 | 14 | 577 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| portable | K-NN | 4 | 413 | 10 | 164 | 0.010 | 0.286 | 0.019 | 0.716 | oui | oui | 2024-11-26 04:50:45 | 2024-11-26 04:50:45 |
| portable | Arbre de décision (CART) | 8 | 289 | 6 | 288 | 0.027 | 0.571 | 0.051 | 0.501 | oui | oui | 2024-11-26 04:50:14 | 2024-11-26 04:50:14 |
| portable | Random Forest ★ | 10 | 255 | 4 | 322 | 0.038 | 0.714 | 0.072 | 0.442 | oui | oui | 2024-11-26 04:50:11 | 2024-11-26 04:50:11 |
| portable | Naïve Bayes gaussien | 8 | 545 | 6 | 32 | 0.014 | 0.571 | 0.028 | 0.945 | oui | oui | 2024-11-26 04:50:14 | 2024-11-26 04:50:14 |
| portable | XGBoost | 9 | 453 | 5 | 124 | 0.019 | 0.643 | 0.038 | 0.785 | oui | oui | 2024-11-26 04:50:14 | 2024-11-26 04:50:14 |


★ = modèle déployé. Matrice de confusion : VP/FP/FN/VN (classe positive = malveillant).


10 faux négatifs et 10 faux positifs les plus nets, modèle déployé du profil full :

| error | stime | srcip | sport | dstip | dsport | proto | service | sttl | dttl | proba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FN | 2024-11-26 04:50:16 | 10.11.26.183 | 53347 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.005 |
| FN | 2024-11-26 04:50:14 | 10.11.26.183 | 53327 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.005 |
| FN | 2024-11-26 04:50:16 | 10.11.26.183 | 53346 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.005 |
| FN | 2024-11-26 04:50:14 | 10.11.26.183 | 53326 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.006 |
| FN | 2024-11-26 04:50:15 | 10.11.26.183 | 53337 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.010 |
| FN | 2024-11-26 04:50:16 | 10.11.26.183 | 53348 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.013 |
| FN | 2024-11-26 04:50:16 | 10.11.26.183 | 53349 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.014 |
| FN | 2024-11-26 04:50:40 | 10.11.26.183 | 53360 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.032 |
| FN | 2024-11-26 04:50:26 | 10.11.26.183 | 53356 | 213.246.109.5 | 443 | tcp | ssl | 128 | 38 | 0.039 |
| FN | 2024-11-26 04:50:11 | 10.11.26.183 | 53322 | 213.246.109.5 | 443 | tcp | ssl | 128 | 38 | 0.051 |


10 faux négatifs et 10 faux positifs les plus nets, modèle déployé du profil portable :

| error | stime | srcip | sport | dstip | dsport | proto | service | sttl | dttl | proba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FN | 2024-11-26 04:50:40 | 10.11.26.183 | 53360 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.380 |
| FN | 2024-11-26 04:50:15 | 10.11.26.183 | 53337 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.393 |
| FN | 2024-11-26 04:50:16 | 10.11.26.183 | 53348 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.407 |
| FN | 2024-11-26 04:50:14 | 10.11.26.183 | 53326 | 193.42.38.139 | 443 | tcp | ssl | 128 | 40 | 0.485 |
| FP | 2024-11-26 04:59:22 | 10.11.26.183 | 53411 | 20.189.173.6 | 443 | tcp | ssl | 128 | 102 | 0.833 |
| FP | 2024-11-26 05:20:06 | 10.11.26.183 | 53459 | 20.42.73.25 | 443 | tcp | ssl | 128 | 101 | 0.833 |
| FP | 2024-11-26 04:51:58 | 10.11.26.183 | 53378 | 104.117.247.162 | 443 | tcp | ssl | 128 | 46 | 0.807 |
| FP | 2024-11-26 04:49:42 | 10.11.26.183 | 53284 | 20.7.2.167 | 443 | tcp | ssl | 128 | 100 | 0.787 |
| FP | 2024-11-26 04:50:01 | 10.11.26.183 | 53314 | 40.126.28.11 | 443 | tcp | ssl | 128 | 104 | 0.787 |
| FP | 2024-11-26 04:50:40 | 10.11.26.183 | 53361 | 104.117.247.99 | 80 | tcp | http | 128 | 46 | 0.787 |
| FP | 2024-11-26 04:50:45 | 10.11.26.183 | 53363 | 104.26.1.231 | 80 | tcp | http | 128 | 44 | 0.786 |
| FP | 2024-11-26 04:50:14 | 10.11.26.183 | 53325 | 52.8.34.0 | 443 | tcp | ssl | 128 | 39 | 0.780 |
| FP | 2024-11-26 05:00:49 | 10.11.26.183 | 53417 | 20.42.73.28 | 443 | tcp | ssl | 128 | 101 | 0.773 |
| FP | 2024-11-26 04:50:15 | 10.11.26.183 | 53339 | 13.56.30.207 | 443 | tcp | ssl | 128 | 39 | 0.767 |


Famille UNSW prédite (multi-classe déployé) pour les flux malveillants : full : {'Analysis': 10, 'Exploits': 3, 'DoS': 1} ; portable : {'Exploits': 13, 'Fuzzers': 1}


### 2024-09-04 — Big Fish (Koi Stealer)

Victime 172.17.0.99 (DESKTOP-RNVO9AT), infection vers 17:35 UTC ; premier flux de la capture : 2024-09-04 17:32:31 UTC.

| profil | modèle | VP | FP | FN | VN | précision | rappel | f1 | FPR (normal) | victime signalée | C2 signalé | 1re alerte C2 (UTC) | 1re vraie alerte (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | Zero-R (baseline) | 0 | 0 | 87 | 438 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | K-NN | 43 | 191 | 44 | 247 | 0.184 | 0.494 | 0.268 | 0.436 | oui | oui | 2024-09-04 17:35:06 | 2024-09-04 17:35:06 |
| full | Arbre de décision (CART) | 0 | 1 | 87 | 437 | 0.000 | 0.000 | 0.000 | 0.002 | oui | non | — | — |
| full | Random Forest | 0 | 12 | 87 | 426 | 0.000 | 0.000 | 0.000 | 0.027 | oui | non | — | — |
| full | Naïve Bayes gaussien | 0 | 52 | 87 | 386 | 0.000 | 0.000 | 0.000 | 0.119 | oui | non | — | — |
| full | Naïve Bayes de Bernoulli | 79 | 224 | 8 | 214 | 0.261 | 0.908 | 0.405 | 0.511 | oui | oui | 2024-09-04 17:35:06 | 2024-09-04 17:35:06 |
| full | Naïve Bayes multinomial | 1 | 55 | 86 | 383 | 0.018 | 0.011 | 0.014 | 0.126 | oui | oui | 2024-09-04 17:44:57 | 2024-09-04 17:44:57 |
| full | SVM (SVC) ★ | 0 | 0 | 87 | 438 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Régression logistique | 0 | 246 | 87 | 192 | 0.000 | 0.000 | 0.000 | 0.562 | oui | non | — | — |
| full | Analyse discriminante linéaire | 0 | 122 | 87 | 316 | 0.000 | 0.000 | 0.000 | 0.279 | oui | non | — | — |
| full | Extra Trees | 0 | 0 | 87 | 438 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | AdaBoost | 0 | 116 | 87 | 322 | 0.000 | 0.000 | 0.000 | 0.265 | oui | non | — | — |
| full | Gradient Boosting (histogrammes) | 0 | 3 | 87 | 435 | 0.000 | 0.000 | 0.000 | 0.007 | oui | non | — | — |
| full | XGBoost | 0 | 1 | 87 | 437 | 0.000 | 0.000 | 0.000 | 0.002 | oui | non | — | — |
| full | Vote souple (RF+ET+XGB) | 0 | 0 | 87 | 438 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Stacking (RF+ET+XGB → LR) | 0 | 0 | 87 | 438 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| portable | Zero-R (baseline) | 0 | 0 | 87 | 438 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| portable | K-NN | 57 | 277 | 30 | 161 | 0.171 | 0.655 | 0.271 | 0.632 | oui | oui | 2024-09-04 17:35:06 | 2024-09-04 17:35:06 |
| portable | Arbre de décision (CART) | 50 | 188 | 37 | 250 | 0.210 | 0.575 | 0.308 | 0.429 | oui | oui | 2024-09-04 17:35:06 | 2024-09-04 17:35:06 |
| portable | Random Forest ★ | 19 | 152 | 68 | 286 | 0.111 | 0.218 | 0.147 | 0.347 | oui | oui | 2024-09-04 17:35:06 | 2024-09-04 17:35:06 |
| portable | Naïve Bayes gaussien | 87 | 393 | 0 | 45 | 0.181 | 1.000 | 0.307 | 0.897 | oui | oui | 2024-09-04 17:35:06 | 2024-09-04 17:35:06 |
| portable | XGBoost | 23 | 250 | 64 | 188 | 0.084 | 0.264 | 0.128 | 0.571 | oui | oui | 2024-09-04 17:35:06 | 2024-09-04 17:35:06 |


★ = modèle déployé. Matrice de confusion : VP/FP/FN/VN (classe positive = malveillant).


10 faux négatifs et 10 faux positifs les plus nets, modèle déployé du profil full :

| error | stime | srcip | sport | dstip | dsport | proto | service | sttl | dttl | proba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FN | 2024-09-04 18:31:52 | 172.17.0.99 | 49918 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.000 |
| FN | 2024-09-04 18:30:50 | 172.17.0.99 | 49916 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.000 |
| FN | 2024-09-04 18:29:48 | 172.17.0.99 | 49915 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.000 |
| FN | 2024-09-04 18:28:46 | 172.17.0.99 | 49914 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.000 |
| FN | 2024-09-04 17:43:56 | 172.17.0.99 | 49840 | 79.124.78.197 | 80 | tcp | - | 128 | 35 | 0.001 |
| FN | 2024-09-04 17:46:59 | 172.17.0.99 | 49850 | 79.124.78.197 | 80 | tcp | - | 128 | 33 | 0.001 |
| FN | 2024-09-04 17:44:57 | 172.17.0.99 | 49842 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.001 |
| FN | 2024-09-04 18:22:46 | 172.17.0.99 | 49909 | 79.124.78.197 | 80 | tcp | - | 128 | 33 | 0.001 |
| FN | 2024-09-04 18:19:06 | 172.17.0.99 | 49906 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.001 |
| FN | 2024-09-04 18:27:38 | 79.124.78.197 | 80 | 172.17.0.99 | 49913 | tcp | - | 41 | 128 | 0.001 |


10 faux négatifs et 10 faux positifs les plus nets, modèle déployé du profil portable :

| error | stime | srcip | sport | dstip | dsport | proto | service | sttl | dttl | proba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FN | 2024-09-04 17:42:55 | 172.17.0.99 | 49840 | 79.124.78.197 | 80 | tcp | http | 128 | 35 | 0.359 |
| FN | 2024-09-04 18:28:46 | 172.17.0.99 | 49914 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.366 |
| FN | 2024-09-04 18:29:48 | 172.17.0.99 | 49915 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.366 |
| FN | 2024-09-04 18:30:50 | 172.17.0.99 | 49916 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.366 |
| FN | 2024-09-04 18:31:52 | 172.17.0.99 | 49918 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.366 |
| FN | 2024-09-04 18:01:12 | 79.124.78.197 | 80 | 172.17.0.99 | 49877 | tcp | - | 41 | 128 | 0.380 |
| FN | 2024-09-04 17:43:56 | 172.17.0.99 | 49840 | 79.124.78.197 | 80 | tcp | - | 128 | 35 | 0.393 |
| FN | 2024-09-04 18:19:06 | 172.17.0.99 | 49906 | 79.124.78.197 | 80 | tcp | - | 128 | 41 | 0.393 |
| FN | 2024-09-04 18:11:24 | 79.124.78.197 | 80 | 172.17.0.99 | 49892 | tcp | - | 41 | 128 | 0.393 |
| FN | 2024-09-04 18:12:42 | 79.124.78.197 | 80 | 172.17.0.99 | 49893 | tcp | - | 41 | 128 | 0.393 |
| FP | 2024-09-04 18:04:38 | 172.17.0.99 | 49885 | 13.70.79.200 | 443 | tcp | ssl | 128 | 102 | 0.833 |
| FP | 2024-09-04 17:34:15 | 172.17.0.99 | 49773 | 20.42.73.28 | 443 | tcp | ssl | 128 | 101 | 0.787 |
| FP | 2024-09-04 17:49:36 | 172.17.0.99 | 49863 | 20.189.173.1 | 443 | tcp | ssl | 128 | 103 | 0.787 |
| FP | 2024-09-04 17:49:35 | 172.17.0.99 | 49861 | 40.126.28.22 | 443 | tcp | ssl | 128 | 104 | 0.773 |
| FP | 2024-09-04 18:16:49 | 172.17.0.99 | 49903 | 23.45.119.147 | 443 | tcp | ssl | 128 | 44 | 0.773 |
| FP | 2024-09-04 17:40:11 | 172.17.0.99 | 49839 | 13.89.179.9 | 443 | tcp | ssl | 128 | 101 | 0.767 |
| FP | 2024-09-04 17:33:42 | 172.17.0.99 | 49771 | 20.10.31.115 | 443 | tcp | ssl | 128 | 100 | 0.767 |
| FP | 2024-09-04 17:44:12 | 172.17.0.99 | 49843 | 20.189.173.26 | 443 | tcp | ssl | 128 | 103 | 0.760 |
| FP | 2024-09-04 18:30:05 | 172.17.0.99 | 49917 | 20.189.173.18 | 443 | tcp | ssl | 128 | 100 | 0.760 |
| FP | 2024-09-04 17:49:36 | 172.17.0.99 | 49864 | 40.119.249.228 | 443 | tcp | ssl | 128 | 98 | 0.752 |


Famille UNSW prédite (multi-classe déployé) pour les flux malveillants : full : {'Analysis': 66, 'Exploits': 14, 'Fuzzers': 7} ; portable : {'Fuzzers': 37, 'Analysis': 32, 'Exploits': 17, 'DoS': 1}


### 2024-08-15 — WarmCookie (WarmCookie)

Victime 10.8.15.133 (DESKTOP-H8ALZBV), infection vers 00:11 UTC ; premier flux de la capture : 2024-08-15 00:09:43 UTC.

| profil | modèle | VP | FP | FN | VN | précision | rappel | f1 | FPR (normal) | victime signalée | C2 signalé | 1re alerte C2 (UTC) | 1re vraie alerte (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | Zero-R (baseline) | 0 | 0 | 310 | 582 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | K-NN | 63 | 120 | 247 | 462 | 0.344 | 0.203 | 0.256 | 0.206 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |
| full | Arbre de décision (CART) | 0 | 1 | 310 | 581 | 0.000 | 0.000 | 0.000 | 0.002 | oui | non | — | — |
| full | Random Forest | 20 | 77 | 290 | 505 | 0.206 | 0.065 | 0.098 | 0.132 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |
| full | Naïve Bayes gaussien | 1 | 129 | 309 | 453 | 0.008 | 0.003 | 0.005 | 0.222 | oui | oui | 2024-08-15 00:11:24 | 2024-08-15 00:11:24 |
| full | Naïve Bayes de Bernoulli | 308 | 457 | 2 | 125 | 0.403 | 0.994 | 0.573 | 0.785 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |
| full | Naïve Bayes multinomial | 45 | 137 | 265 | 445 | 0.247 | 0.145 | 0.183 | 0.235 | oui | oui | 2024-08-15 00:11:24 | 2024-08-15 00:11:24 |
| full | SVM (SVC) ★ | 0 | 0 | 310 | 582 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Régression logistique | 2 | 289 | 308 | 293 | 0.007 | 0.006 | 0.007 | 0.497 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |
| full | Analyse discriminante linéaire | 2 | 328 | 308 | 254 | 0.006 | 0.006 | 0.006 | 0.564 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |
| full | Extra Trees | 3 | 3 | 307 | 579 | 0.500 | 0.010 | 0.019 | 0.005 | oui | oui | 2024-08-15 00:13:01 | 2024-08-15 00:13:01 |
| full | AdaBoost | 3 | 237 | 307 | 345 | 0.013 | 0.010 | 0.011 | 0.407 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |
| full | Gradient Boosting (histogrammes) | 0 | 0 | 310 | 582 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | XGBoost | 0 | 0 | 310 | 582 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Vote souple (RF+ET+XGB) | 0 | 0 | 310 | 582 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Stacking (RF+ET+XGB → LR) | 0 | 0 | 310 | 582 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| portable | Zero-R (baseline) | 0 | 0 | 310 | 582 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| portable | K-NN | 306 | 332 | 4 | 250 | 0.480 | 0.987 | 0.646 | 0.570 | oui | oui | 2024-08-15 00:11:24 | 2024-08-15 00:11:24 |
| portable | Arbre de décision (CART) | 297 | 331 | 13 | 251 | 0.473 | 0.958 | 0.633 | 0.569 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |
| portable | Random Forest ★ | 235 | 354 | 75 | 228 | 0.399 | 0.758 | 0.523 | 0.608 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |
| portable | Naïve Bayes gaussien | 309 | 526 | 1 | 56 | 0.370 | 0.997 | 0.540 | 0.904 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |
| portable | XGBoost | 48 | 304 | 262 | 278 | 0.136 | 0.155 | 0.145 | 0.522 | oui | oui | 2024-08-15 00:10:58 | 2024-08-15 00:10:58 |


★ = modèle déployé. Matrice de confusion : VP/FP/FN/VN (classe positive = malveillant).


10 faux négatifs et 10 faux positifs les plus nets, modèle déployé du profil full :

| error | stime | srcip | sport | dstip | dsport | proto | service | sttl | dttl | proba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FN | 2024-08-15 00:13:15 | 10.8.15.133 | 49810 | 72.5.43.29 | 80 | tcp | - | 128 | 128 | 0.045 |
| FN | 2024-08-15 00:10:58 | 10.8.15.133 | 49786 | 104.21.55.70 | 80 | tcp | - | 128 | 128 | 0.061 |
| FN | 2024-08-15 00:13:37 | 10.8.15.133 | 49842 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.068 |
| FN | 2024-08-15 00:13:55 | 10.8.15.133 | 49845 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.069 |
| FN | 2024-08-15 00:39:50 | 10.8.15.133 | 50184 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.070 |
| FN | 2024-08-15 00:18:53 | 10.8.15.133 | 49929 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.070 |
| FN | 2024-08-15 00:18:25 | 10.8.15.133 | 49923 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.070 |
| FN | 2024-08-15 00:18:32 | 10.8.15.133 | 49925 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.072 |
| FN | 2024-08-15 00:15:13 | 10.8.15.133 | 49882 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.072 |
| FN | 2024-08-15 00:18:21 | 10.8.15.133 | 49922 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.072 |


10 faux négatifs et 10 faux positifs les plus nets, modèle déployé du profil portable :

| error | stime | srcip | sport | dstip | dsport | proto | service | sttl | dttl | proba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FN | 2024-08-15 00:13:01 | 10.8.15.133 | 49819 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.353 |
| FN | 2024-08-15 00:27:59 | 10.8.15.133 | 50055 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.467 |
| FN | 2024-08-15 00:36:54 | 10.8.15.133 | 50150 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.473 |
| FN | 2024-08-15 00:10:58 | 10.8.15.133 | 49786 | 104.21.55.70 | 80 | tcp | - | 128 | 128 | 0.478 |
| FN | 2024-08-15 00:21:13 | 10.8.15.133 | 49963 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.480 |
| FN | 2024-08-15 00:15:22 | 10.8.15.133 | 49884 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.480 |
| FN | 2024-08-15 00:22:46 | 10.8.15.133 | 49990 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.480 |
| FN | 2024-08-15 00:39:50 | 10.8.15.133 | 50184 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.480 |
| FN | 2024-08-15 00:29:05 | 10.8.15.133 | 50065 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.486 |
| FN | 2024-08-15 00:30:18 | 10.8.15.133 | 50080 | 72.5.43.29 | 80 | tcp | http | 128 | 128 | 0.486 |
| FP | 2024-08-15 00:11:25 | 10.8.15.133 | 49803 | 199.232.210.172 | 80 | tcp | http | 128 | 128 | 0.820 |
| FP | 2024-08-15 00:20:09 | 10.8.15.133 | 49952 | 20.44.10.122 | 443 | tcp | ssl | 128 | 128 | 0.813 |
| FP | 2024-08-15 00:10:09 | 10.8.15.133 | 49729 | 51.116.253.170 | 443 | tcp | ssl | 128 | 128 | 0.807 |
| FP | 2024-08-15 00:16:27 | 10.8.15.133 | 49896 | 40.126.29.10 | 443 | tcp | ssl | 128 | 128 | 0.807 |
| FP | 2024-08-15 00:25:17 | 10.8.15.133 | 50020 | 20.25.227.174 | 443 | tcp | ssl | 128 | 128 | 0.807 |
| FP | 2024-08-15 00:10:47 | 10.8.15.133 | 49770 | 23.205.110.12 | 443 | tcp | ssl | 128 | 128 | 0.793 |
| FP | 2024-08-15 00:10:49 | 10.8.15.133 | 49777 | 204.79.197.219 | 443 | tcp | ssl | 128 | 128 | 0.793 |
| FP | 2024-08-15 00:13:13 | 10.8.15.133 | 49826 | 40.126.29.5 | 443 | tcp | ssl | 128 | 128 | 0.793 |
| FP | 2024-08-15 00:27:52 | 10.8.15.133 | 50053 | 52.168.117.170 | 443 | tcp | ssl | 128 | 128 | 0.793 |
| FP | 2024-08-15 00:40:45 | 10.8.15.133 | 50196 | 52.113.194.132 | 443 | tcp | ssl | 128 | 128 | 0.793 |


Famille UNSW prédite (multi-classe déployé) pour les flux malveillants : full : {'Exploits': 306, 'Analysis': 3, 'DoS': 1} ; portable : {'Exploits': 288, 'Analysis': 18, 'Fuzzers': 2, 'DoS': 1, 'Reconnaissance': 1}


### 2024-07-30 — You dirty rat (STRRAT)

Victime 172.16.1.66 (DESKTOP-SKBR25F), infection vers 02:40 UTC ; premier flux de la capture : 2024-07-30 02:38:48 UTC.

| profil | modèle | VP | FP | FN | VN | précision | rappel | f1 | FPR (normal) | victime signalée | C2 signalé | 1re alerte C2 (UTC) | 1re vraie alerte (UTC) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | Zero-R (baseline) | 0 | 0 | 2 | 274 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | K-NN | 2 | 33 | 0 | 241 | 0.057 | 1.000 | 0.108 | 0.120 | oui | oui | 2024-07-30 02:40:05 | 2024-07-30 02:40:05 |
| full | Arbre de décision (CART) | 0 | 1 | 2 | 273 | 0.000 | 0.000 | 0.000 | 0.004 | oui | non | — | — |
| full | Random Forest | 0 | 44 | 2 | 230 | 0.000 | 0.000 | 0.000 | 0.161 | oui | non | — | — |
| full | Naïve Bayes gaussien | 0 | 60 | 2 | 214 | 0.000 | 0.000 | 0.000 | 0.219 | oui | non | — | — |
| full | Naïve Bayes de Bernoulli | 2 | 189 | 0 | 85 | 0.010 | 1.000 | 0.021 | 0.690 | oui | oui | 2024-07-30 02:40:05 | 2024-07-30 02:40:05 |
| full | Naïve Bayes multinomial | 0 | 63 | 2 | 211 | 0.000 | 0.000 | 0.000 | 0.230 | oui | non | — | — |
| full | SVM (SVC) ★ | 0 | 0 | 2 | 274 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Régression logistique | 0 | 116 | 2 | 158 | 0.000 | 0.000 | 0.000 | 0.423 | oui | non | — | — |
| full | Analyse discriminante linéaire | 0 | 135 | 2 | 139 | 0.000 | 0.000 | 0.000 | 0.493 | oui | non | — | — |
| full | Extra Trees | 0 | 0 | 2 | 274 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | AdaBoost | 0 | 97 | 2 | 177 | 0.000 | 0.000 | 0.000 | 0.354 | oui | non | — | — |
| full | Gradient Boosting (histogrammes) | 0 | 0 | 2 | 274 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | XGBoost | 0 | 0 | 2 | 274 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Vote souple (RF+ET+XGB) | 0 | 0 | 2 | 274 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| full | Stacking (RF+ET+XGB → LR) | 0 | 0 | 2 | 274 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| portable | Zero-R (baseline) | 0 | 0 | 2 | 274 | 0.000 | 0.000 | 0.000 | 0.000 | non | non | — | — |
| portable | K-NN | 2 | 138 | 0 | 136 | 0.014 | 1.000 | 0.028 | 0.504 | oui | oui | 2024-07-30 02:40:05 | 2024-07-30 02:40:05 |
| portable | Arbre de décision (CART) | 2 | 130 | 0 | 144 | 0.015 | 1.000 | 0.030 | 0.474 | oui | oui | 2024-07-30 02:40:05 | 2024-07-30 02:40:05 |
| portable | Random Forest ★ | 2 | 139 | 0 | 135 | 0.014 | 1.000 | 0.028 | 0.507 | oui | oui | 2024-07-30 02:40:05 | 2024-07-30 02:40:05 |
| portable | Naïve Bayes gaussien | 2 | 260 | 0 | 14 | 0.008 | 1.000 | 0.015 | 0.949 | oui | oui | 2024-07-30 02:40:05 | 2024-07-30 02:40:05 |
| portable | XGBoost | 2 | 128 | 0 | 146 | 0.015 | 1.000 | 0.030 | 0.467 | oui | oui | 2024-07-30 02:40:05 | 2024-07-30 02:40:05 |


★ = modèle déployé. Matrice de confusion : VP/FP/FN/VN (classe positive = malveillant).


10 faux négatifs et 10 faux positifs les plus nets, modèle déployé du profil full :

| error | stime | srcip | sport | dstip | dsport | proto | service | sttl | dttl | proba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FN | 2024-07-30 02:40:06 | 172.16.1.66 | 49755 | 208.95.112.1 | 80 | tcp | http | 128 | 128 | 0.182 |
| FN | 2024-07-30 02:40:05 | 172.16.1.66 | 49754 | 141.98.10.79 | 12132 | tcp | - | 128 | 128 | 0.393 |


10 faux négatifs et 10 faux positifs les plus nets, modèle déployé du profil portable :

| error | stime | srcip | sport | dstip | dsport | proto | service | sttl | dttl | proba |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| FP | 2024-07-30 02:39:24 | 172.16.1.66 | 49741 | 20.7.2.167 | 443 | tcp | ssl | 128 | 128 | 0.827 |
| FP | 2024-07-30 02:42:12 | 172.16.1.66 | 49793 | 52.113.194.132 | 443 | tcp | ssl | 128 | 128 | 0.807 |
| FP | 2024-07-30 02:40:41 | 172.16.1.66 | 49786 | 20.166.2.191 | 443 | tcp | ssl | 128 | 128 | 0.793 |
| FP | 2024-07-30 02:44:17 | 172.16.1.66 | 49817 | 23.198.7.168 | 443 | tcp | ssl | 128 | 128 | 0.793 |
| FP | 2024-07-30 02:44:17 | 172.16.1.66 | 49818 | 23.215.55.133 | 443 | tcp | ssl | 128 | 128 | 0.793 |
| FP | 2024-07-30 02:44:18 | 172.16.1.66 | 49819 | 23.46.192.165 | 443 | tcp | ssl | 128 | 128 | 0.793 |
| FP | 2024-07-30 02:39:17 | 172.16.1.66 | 49736 | 204.79.197.203 | 443 | tcp | ssl | 128 | 128 | 0.787 |
| FP | 2024-07-30 02:38:49 | 172.16.1.66 | 49690 | 20.189.173.16 | 443 | tcp | ssl | 128 | 128 | 0.780 |
| FP | 2024-07-30 02:39:14 | 172.16.1.66 | 49731 | 13.69.239.79 | 443 | tcp | ssl | 128 | 128 | 0.773 |
| FP | 2024-07-30 02:40:11 | 172.16.1.66 | 49756 | 52.191.219.104 | 443 | tcp | ssl | 128 | 128 | 0.773 |


Famille UNSW prédite (multi-classe déployé) pour les flux malveillants : full : {'Exploits': 1, 'DoS': 1} ; portable : {'DoS': 1, 'Exploits': 1}


### Compatibilité des features (exercices)

| exercice | dérive (complet) | TTL en dérive | features les plus décalées (PSI) | valeurs jamais vues (part des flux) | sttl les plus fréquents |
| --- | --- | --- | --- | --- | --- |
| 2024-11-26 | high (35/39) | dttl, ct_state_ttl, sttl | dttl 5.55, ct_src_ltm 5.34, sload 4.35, sloss 4.3, ct_srv_src 3.84 | — | {128: 387, 0: 189, 1: 3, 4: 2, 44: 2} |
| 2024-09-04 | high (31/39) | dttl, ct_state_ttl, sttl | dttl 5.6, sloss 4.21, sload 4.14, dloss 3.77, ct_src_ltm 3.48 | — | {128: 336, 0: 146, 41: 25, 33: 3, 35: 3} |
| 2024-08-15 | high (33/39) | dttl, ct_state_ttl, sttl | dttl 6.15, ct_src_ltm 5.04, synack 3.52, dloss 3.43, ct_src_dport_ltm 3.37 | — | {128: 828, 0: 40, 1: 21, 4: 3} |
| 2024-07-30 | high (32/39) | dttl, ct_state_ttl, sttl | dttl 6.13, ct_srv_src 6.01, ct_src_ltm 5.72, sloss 4.2, synack 3.98 | — | {128: 262, 0: 15, 1: 3, 4: 1} |


## 2. Corpus sans vérité terrain par flux

93 fichiers listés, 92 analysés ; statuts : {'ok': 92, 'absent': 1}. Mesure : part des flux classés malveillants par fichier. Une capture d'infection contient aussi beaucoup de trafic Windows normal : ce pourcentage n'est **pas** un rappel.


### Par catégorie (hors Scans_Probes)

| category | pct_full_svm | pct_full_xgboost | pct_portable_random_forest | pct_portable_xgboost | fichiers | flux |
| --- | --- | --- | --- | --- | --- | --- |
| RAT | 2.8 % | 0.0 % | 60.3 % | 70.2 % | 9 | 1070 |
| Infostealer | 0.9 % | 0.0 % | 67.0 % | 68.5 % | 26 | 3468 |
| Keylogger_Exfil | 0.1 % | 0.0 % | 83.0 % | 75.7 % | 7 | 3343 |
| Botnet_IoT | 0.1 % | 49.9 % | 1.3 % | 4.3 % | 2 | 63286 |
| Other_Malware | 0.1 % | 0.0 % | 50.9 % | 52.6 % | 5 | 809 |
| Loader | 0.0 % | 0.1 % | 57.4 % | 65.4 % | 20 | 4279 |
| Banking_Trojan | 0.0 % | 0.0 % | 17.1 % | 67.3 % | 1 | 1041 |
| C2_Framework | 0.0 % | 0.0 % | 27.3 % | 80.6 % | 1 | 527 |
| Exploit | 0.0 % | 0.0 % | 100.0 % | 100.0 % | 1 | 1 |
| Infostealer_macOS | 0.0 % | 0.0 % | 100.0 % | 100.0 % | 1 | 6 |
| Mobile | 0.0 % | 0.0 % | 25.5 % | 28.9 % | 1 | 619 |
| Phishing | 0.0 % | 0.0 % | 85.2 % | 92.6 % | 1 | 27 |


### Par famille (hors Scans_Probes)

| family | pct_full_svm | pct_full_xgboost | pct_portable_random_forest | pct_portable_xgboost | fichiers | flux |
| --- | --- | --- | --- | --- | --- | --- |
| AsyncRAT | 8.3 % | 0.0 % | 79.5 % | 84.4 % | 3 | 88 |
| StealC | 4.2 % | 0.0 % | 61.5 % | 59.6 % | 4 | 508 |
| XLoader_Formbook | 0.5 % | 0.0 % | 69.1 % | 62.0 % | 2 | 3289 |
| LummaStealer | 0.4 % | 0.0 % | 65.4 % | 65.4 % | 13 | 1435 |
| Pikabot | 0.2 % | 0.2 % | 52.6 % | 70.6 % | 1 | 435 |
| Redtail | 0.1 % | 49.9 % | 1.3 % | 4.3 % | 2 | 63286 |
| ClickFix_Unknown | 0.1 % | 0.0 % | 60.0 % | 64.0 % | 4 | 795 |
| AgentTesla | 0.0 % | 0.0 % | 100.0 % | 72.7 % | 2 | 17 |
| Android | 0.0 % | 0.0 % | 25.5 % | 28.9 % | 1 | 619 |
| Astaroth_Guildma | 0.0 % | 0.0 % | 17.1 % | 67.3 % | 1 | 1041 |
| GootLoader | 0.0 % | 0.0 % | 75.2 % | 78.7 % | 4 | 545 |
| KoiLoader_KoiStealer | 0.0 % | 0.0 % | 58.8 % | 59.6 % | 4 | 1296 |
| Latrodectus | 0.0 % | 0.0 % | 41.8 % | 46.7 % | 3 | 1710 |
| MacSync_macOS | 0.0 % | 0.0 % | 100.0 % | 100.0 % | 1 | 6 |
| Danabot | 0.0 % | 0.6 % | 71.4 % | 74.4 % | 2 | 493 |
| DarkGate | 0.0 % | 0.0 % | 46.8 % | 50.5 % | 4 | 608 |
| Exploit | 0.0 % | 0.0 % | 100.0 % | 100.0 % | 1 | 1 |
| CobaltStrike | 0.0 % | 0.0 % | 27.3 % | 80.6 % | 1 | 527 |
| Phishing | 0.0 % | 0.0 % | 85.2 % | 92.6 % | 1 | 27 |
| NetSupportRAT | 0.0 % | 0.0 % | 28.7 % | 55.3 % | 2 | 780 |
| MeduzaStealer | 0.0 % | 0.0 % | 68.7 % | 89.1 % | 2 | 218 |
| Matanbuchus | 0.0 % | 0.0 % | 72.0 % | 76.5 % | 1 | 132 |
| RaspberryRobin | 0.0 % | 0.0 % | 37.6 % | 65.7 % | 2 | 141 |
| RedlineStealer | 0.0 % | 0.0 % | 100.0 % | 100.0 % | 1 | 3 |
| RMS_RAT | 0.0 % | 0.0 % | 7.5 % | 5.7 % | 1 | 174 |
| PureLogs | 0.0 % | 0.0 % | 100.0 % | 100.0 % | 1 | 4 |
| Rhadamanthys | 0.0 % | 0.0 % | 75.0 % | 75.0 % | 1 | 4 |
| RemcosRAT | 0.0 % | 0.0 % | 81.8 % | 90.9 % | 1 | 11 |
| SnakeKeylogger_VIPRecovery | 0.0 % | 0.0 % | 81.0 % | 86.8 % | 3 | 37 |
| SSLoad | 0.0 % | 0.0 % | 72.7 % | 89.1 % | 2 | 117 |
| Unidentified | 0.0 % | 0.0 % | 14.3 % | 7.1 % | 1 | 14 |
| VNC | 0.0 % | 0.0 % | 100.0 % | 100.0 % | 1 | 10 |
| WikiLoader | 0.0 % | 0.0 % | 45.9 % | 44.9 % | 1 | 98 |
| XWorm | 0.0 % | 0.0 % | 57.1 % | 71.4 % | 1 | 7 |


### Scans_Probes (présentés à part : scans **et** trafic web normal reçus par un serveur)

| file | n_flows | pct_full_svm | pct_full_xgboost | pct_portable_random_forest | pct_portable_xgboost |
| --- | --- | --- | --- | --- | --- |
| 2024-12-18-one-week-of-server-scans-and-probes-and-web-traffic.pcap | 162219 | 0.2 % | 0.0 % | 1.7 % | 6.1 % |
| 2024-10-17-two-days-of-server-scans-and-probes-and-web-traffic.pcap | 44304 | 0.2 % | 0.0 % | 4.8 % | 8.7 % |
| 2024-09-12-approximately-11-days-of-server-scans-and-probes.pcap | 131958 | 0.3 % | 0.0 % | 5.1 % | 15.5 % |
| 2024-08-30-approximately-11-days-of-server-scans-and-probes.pcap | 152041 | 0.3 % | 0.0 % | 3.9 % | 16.1 % |
| 2024-08-08-sixteen-days-of-server-scans-and-probes.pcap | 234650 | 0.1 % | 0.0 % | 3.8 % | 13.4 % |
| 2024-07-23-eight-days-of-server-scans-and-probes.pcap | 128431 | 0.1 % | 0.0 % | 3.2 % | 13.5 % |
| 2024-06-08-three-days-of-server-scans-and-probes.pcap | 47608 | 0.2 % | 0.0 % | 3.3 % | 11.9 % |
| 2025-12-28-ten-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 140921 | 0.1 % | 0.0 % | 5.9 % | 11.2 % |
| 2025-12-07-seven-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 93201 | 0.1 % | 0.0 % | 5.9 % | 13.8 % |
| 2025-11-23-ten-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 137392 | 0.2 % | 0.0 % | 6.7 % | 18.0 % |
| 2025-11-10-ten-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 125282 | 0.2 % | 0.0 % | 7.4 % | 9.8 % |
| 2025-09-07-seven-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 93891 | 0.2 % | 0.0 % | 14.6 % | 10.9 % |
| 2025-08-12-ten-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 163369 | 0.2 % | 0.0 % | 23.3 % | 14.9 % |
| 2025-08-02-ten-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 162778 | 0.1 % | 0.0 % | 5.0 % | 21.7 % |
| 2025-07-23-ten-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 140687 | 0.2 % | 0.0 % | 6.3 % | 26.0 % |
| 2025-06-10-ten-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 139250 | 0.1 % | 0.0 % | 6.5 % | 21.1 % |
| 2025-05-31-ten-days-of-scans-and-probes-and-web-traffic-hitting-my-web-server.pcap | 136649 | 0.2 % | 0.0 % | 6.4 % | 17.3 % |


### TTL observés dans le corpus

Part moyenne des flux dont le TTL source vaut 63/64/127/128 (systèmes actuels) : 74.0 % ; qui vaut 62 ou 254 (valeurs des attaquants du banc UNSW-NB15) : 0.0 %.


Fichiers non analysés :

| file | status |
| --- | --- |
| Keylogger_Exfil/XLoader_Formbook/2025-08-11-XLoader-infection-traffic.pcap | absent |


## 3. Limites de cette évaluation

- **Vérité terrain par adresse, pas par contenu.** Un flux est malveillant s'il relie la victime à une IP IOC (ou à l'IP d'un
  domaine IOC sur les ports 80/443). Le reste du trafic d'une machine infectée (mises à jour Windows, télémétrie…) est compté
  normal, ce qui est correct au niveau du flux mais ignore les étapes non identifiées par le corrigé.
- **Peu de flux malveillants** dans deux exercices (14 et 2) : leurs F1 varient beaucoup pour un seul flux de différence.
- **Corpus sans étiquette par flux** : la part de flux signalés mélange vrais positifs et fausses alertes ; elle ne permet de
  comparer que des tendances (profil complet ≈ muet, profil portable ≈ bavard).
- **Extracteur** : réimplémentation d'Argus/Bro (fenêtres `ct_*` de 100 connexions, délai d'inactivité 60 s) ; les valeurs
  peuvent différer de celles du vrai Argus, ce qui ajoute une part de dérive non imputable au trafic.
- Les modèles n'ont pas été modifiés ; seuil 0,5 partout (le seuil n'a pas été réglé sur ces données, ce serait une fuite).

## 4. Recommandations

1. **Ne pas déployer ces modèles tels quels sur un réseau actuel** : le profil complet ne voit rien (TTL), le profil portable
   déclenche trop de fausses alertes pour être exploitable.
2. **Réentraîner sur du trafic réel, varié et étiqueté par flux** : CIC-IDS2017 / CSE-CIC-IDS2018, CTU-13 et des captures MTA
   étiquetées comme ici (le script produit déjà des étiquettes par flux pour les exercices avec corrigé) ; valider par
   *capture* ou par *jour* (jamais des flux d'une même infection des deux côtés).
3. **Retirer les features liées au banc de test** : TTL (`sttl`, `dttl`, `ct_state_ttl`) et les compteurs `ct_*` en fenêtre fixe
   de 100 connexions, qui dépendent du débit du réseau observé ; préférer des fenêtres temporelles.
4. **Ajouter des features adaptées au trafic chiffré moderne** : TLS (SNI, empreinte JA3/JA4, certificat auto-signé ou récent),
   DNS (entropie et âge du domaine, NXDOMAIN), HTTP (URI, User-Agent, POST vers des chemins rares), régularité des connexions
   (*beaconing*) par couple hôte/serveur, et agrégation par hôte plutôt que par flux.
5. **Évaluer au niveau de l'incident** (hôte infecté signalé, délai avant la première vraie alerte) en plus du F1 par flux,
   et régler le seuil sur un jeu de validation du réseau cible.
