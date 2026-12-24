# S8 - Rapport de tests (T1 à T16)

Généré le 24/12/2026 par `python -m scripts.test_report`. Chaque valeur vient du fichier indiqué : relancer le script après chaque nouvelle mesure.

**Bilan : 11 OK, 4 en échec, 1 à faire** sur 16 tests.
Suite pytest complète : 153 passed, 1 skipped, 26 warnings in 117.16s (0:01:57).

| ID | Test | Critère | Resp. | Mesure | Verdict | Source |
|---|---|---|---|---|---|---|
| T1 | Chargement des datasets | Nombre de sujets, d'essais et de labels conforme | A | 2 réussi(s), 0 échec(s) | ✅ OK | pytest |
| T2 | Configurations d'électrodes | 64, 17 et 3 canaux, noms et ordre corrects | A | 5 réussi(s), 0 échec(s) | ✅ OK | pytest |
| T3 | Filtrage | Atténuation ≥ 20 dB hors 8–30 Hz et à 60 Hz | A | 11 réussi(s), 0 échec(s) | ✅ OK | pytest |
| T4 | Découpage en époques | 100 % des labels corrects, aucune fuite | A | 3 réussi(s), 0 échec(s) | ✅ OK | pytest |
| T5 | 2 classes, config B | Précision ≥ 70 % (objectif 75 %) | A | 62.2% (riemann) | ❌ ÉCHEC | s3_baselines.csv |
| T6 | 2 classes, config C | Précision ≥ 62 %, kappa ≥ 0,25 | A | 56.6%, kappa 0.13 (csp_lda) | ❌ ÉCHEC | s3_baselines.csv |
| T7 | 5 classes, config B | Précision ≥ 40 % | A | 46.1% (riemann) | ✅ OK | s4_5classes.csv |
| T8 | Benchmark BCI IV 2a | Précision ≥ 65 % | A | 67.4%, kappa 0.56 (riemann) | ✅ OK | s4_bci2a.csv |
| T9 | Généralisation inter-sujets | ≥ 60 % sans calibration ; gain ≥ +5 points | A | sans calibration 61.4%, gain +4.7 pts | ❌ ÉCHEC | s7_t9_2classes.csv |
| T10 | Robustesse | Perte ≤ 10 points | A | pire : bruit 5 dB (+11.6 pts) | ❌ ÉCHEC | s7_t10.csv |
| T11 | Lecteur de dataset | Dérive < 1 %, aucun échantillon perdu | B | dérive +0.000 %, 0 échantillon(s) perdu(s) | ✅ OK | resultats_T11.txt |
| T12 | Latence du traitement | < 200 ms (médiane), < 300 ms (95e centile) | A | médiane 2.0 ms, p95 2.3 ms | ✅ OK | s9_t12.md |
| T13 | Latence de bout en bout | < 500 ms hors durée de fenêtre | B | 50 messages, latence médiane 17.6 ms, 95e centile 29.6 ms, max 31.6 ms | ✅ OK | resultats_T13.txt |
| T14 | Cohérence avatar | 100 % des animations correctes | B | 100 reçus, 100 animations correctes, 0 erreurs, 0 doublons | ✅ OK | resultats_T14.txt |
| T15 | Précision en ligne | Écart ≤ 5 points avec le hors ligne | A + B | écart moyen 0.9 pts, max 2.1 pts, 10 sujets | ✅ OK | s9_t15.csv |
| T16 | Stabilité | 0 crash, ≥ 30 FPS, mémoire stable | B | — (resultats_T16.txt absent, Étudiant B) | ⏳ À FAIRE |  |

## Tests en échec

Les seuils de précision sont des propositions du cahier « à valider avec l'encadrant » (section 6). Analyse et piste de correction de chaque échec : `docs/S8_TESTS.md`.

- **T5** (2 classes, config B) : 62.2% (riemann) — critère : Précision ≥ 70 % (objectif 75 %)
- **T6** (2 classes, config C) : 56.6%, kappa 0.13 (csp_lda) — critère : Précision ≥ 62 %, kappa ≥ 0,25
- **T9** (Généralisation inter-sujets) : sans calibration 61.4%, gain +4.7 pts — critère : ≥ 60 % sans calibration ; gain ≥ +5 points
- **T10** (Robustesse) : pire : bruit 5 dB (+11.6 pts) — critère : Perte ≤ 10 points
