# S8 — Cahier de tests T1–T16, vue pédagogique, EEGNet (Étudiant A)

Semaine 8 · Étudiant A (Signal & IA) · 28/11/2026

Objectif S8 (cahier, section 5) : exécuter tout le cahier de tests et remplir le
tableau de résultats, corriger les tests en échec, EEGNet en option, exporter pour
l'interface les étapes intermédiaires d'une fenêtre.

## 1. Commandes (depuis `backend/`)

```powershell
# étapes d'une fenêtre : exemple JSON pour B + figure du rapport
python -m scripts.export_steps --subject 9
python -m scripts.export_steps --subject 9 --tout      # toutes les fenêtres -> data/etapes/S009.jsonl

# EEGNet (optionnel) : installer PyTorch une fois, puis comparer aux modèles classiques
pip install torch
python -m scripts.evaluate --models riemann eegnet --configs B --name s8_eegnet_2classes

# rapport de tests : lance pytest puis lit tous les fichiers de résultats
python -m scripts.test_report
```

→ `docs/results/s8_rapport_tests.md` (une ligne par test : mesure, verdict, fichier source).

## 2. Comment le rapport est construit (`handmind/test_plan.py`)

| Tests | D'où vient le verdict |
|---|---|
| T1–T4 | pytest (tests nommés `test_T1_…` à `test_T4_…`). T1 est ignoré tant que PhysioNet n'est pas téléchargé sur la machine. |
| T5, T6 | `s3_baselines.csv` (meilleur modèle en config B / C) |
| T7 | `s4_5classes.csv` |
| T8 | `s4_bci2a.csv` |
| T9 | `s7_t9_2classes.csv` (sinon `s4_loso_2classes.csv`, gain non mesuré) |
| T10 | `s7_t10.csv` (perturbations nominales) |
| T12 | `s9_t12.md`, sinon `s6_t12.md` |
| T15 | `s9_t15.csv` (10 sujets), sinon les fichiers S6 (« À FAIRE » tant qu'il n'y a pas 10 sujets) |
| T11, T13, T14, T16 | fichiers de l'Étudiant B `docs/resultats_T1x.txt` (ligne « VERDICT : RÉUSSI » ou « -> RÉUSSI ») |

Rien n'est recalculé : relancer `test_report` après chaque nouvelle mesure.

**À faire côté B pour T16** : écrire `docs/resultats_T16.txt` avec une ligne
`T16 : 30 min, 0 crash, FPS min …, mémoire … -> RÉUSSI` (même format que T13/T14).

## 3. Résultats mesurés (24/12/2026)

Tableau complet et à jour : `docs/results/s8_rapport_tests.md`.

| Test | Mesure | Verdict |
|---|---|---|
| T1 à T4 | tests pytest | OK |
| T5 | 62,2 % (Riemann, config B, 20 sujets) ; 64,0 % sur 95 sujets | ÉCHEC (seuil 70 %) |
| T6 | 56,6 %, kappa 0,13 (config C, 20 sujets) ; 60,1 %, kappa 0,20 sur 95 sujets | ÉCHEC (62 %, kappa 0,25) |
| T7 | 46,1 % (Riemann, config B) | OK (seuil 40 %) |
| T8 | 67,4 %, kappa 0,56 (Riemann) | OK |
| T9 | 61,4 % sans calibration (OK), gain +4,7 points | ÉCHEC de peu (gain ≥ +5) |
| T10 | électrode perdue et clignements ≤ 1,6 point ; bruit 5 dB 11,6 points | ÉCHEC sur le bruit seul |
| T11, T13, T14 | fichiers de B | OK |
| T12 | médiane 2,0 ms, p95 2,3 ms | OK |
| T15 | écart moyen 0,9 point, max 2,1 points, 10 sujets | OK |
| T16 | fichier de B absent | À FAIRE (B) |

## 4. Tests en échec : analyse et correction

**T5 / T6 (2 classes intra-sujet).** La chaîne n'est pas en cause : sur BCI IV 2a,
le même code atteint le niveau du vainqueur de la compétition (T8 : kappa 0,56).
L'écart vient des données PhysioNet : seulement **45 essais main gauche / main
droite par sujet** (~22 par classe) pour entraîner et tester, des sujets non
entraînés à l'imagerie motrice, et beaucoup de sujets proches du hasard (9/20
seulement au-dessus du seuil de hasard en S3). Les seuils de la section 6 sont
des propositions « à valider avec l'encadrant ».

Pistes, à présenter à l'encadrant plutôt qu'à régler en douce sur les sujets de test :
1. Garder les seuils et documenter l'échec avec cette analyse (honnête, recommandé).
2. Valider un seuil adapté à PhysioNet (par ex. « ≥ 60 % et significatif sur le groupe »).
3. Mesurer T5 sur les sujets de démo (S9, `s9_intra_2classes.csv`) pour un chiffre
   jamais vu pendant le développement.

**T9.** Mesuré sur les 95 sujets d'entraînement, le LOSO passe (61,4 %). Le gain de
calibration reste juste sous le seuil (+4,7 points) : détail dans
`S7_ROBUSTESSE_CALIBRATION.md`. Ne pas continuer à régler le poids jusqu'à passer 5 points.

**T10.** La perte d'une électrode est corrigée (11 → 1,6 point). Le bruit blanc à 5 dB
reste en échec : les directions les plus faibles de la covariance, que Riemann utilise,
sont couvertes par le bruit.

## 5. Vue « du signal au mouvement » : export des étapes

Voir `docs/S8_ETAPES.md` (proposition de protocole v1.3 pour l'Étudiant B).
`OnlineClassifier(..., keep_steps=True)` construit pour chaque décision un message
`{"type": "etapes", ...}` : signal brut et filtré sur C3/Cz/C4, puissance mu/bêta
et sa variation par rapport à la référence, probabilités, votes, décision. Le pont
l'envoie avec `--etapes`. Le calcul a lieu **après** la mesure T12 (il ne compte pas
dans la latence du classifieur).

## 6. EEGNet (optionnel, `handmind/eegnet.py`)

EEGNet-8,2 (Lawhern et al., 2018), noyau temporel de 0,5 s (80 échantillons à
160 Hz), ~2 000 poids, enveloppé comme un classifieur scikit-learn. Il n'est **pas**
dans les modèles par défaut (`MODELS`) : il faut le demander par son nom
(`--models eegnet`). Il apprend lui-même les trois étapes des pipelines classiques
(bande de fréquence, filtre spatial, classification). Avec ~36 essais
d'entraînement par pli, ne pas s'attendre à ce qu'il batte Riemann : c'est le résultat
classique sur peu de données, et c'est en soi une conclusion pour le rapport.

## 7. Fichiers

**Nouveaux** : `handmind/online/steps.py`, `handmind/test_plan.py`,
`handmind/eegnet.py`, `scripts/export_steps.py`, `scripts/test_report.py`,
`tests/test_s8.py` (13 tests).

**Modifiés** : `online/classifier.py` (`keep_steps`, `pop_steps()`, tampon brut),
`server/pont_classifieur.py` (`--etapes`, `--etapes-tous`), `models.py`
(`OPTIONAL_MODELS`, `ALL_MODELS`), `evaluate.py` / `evaluate_loso.py` (choix
`eegnet`), `tests/test_models.py` (« eegnet » n'est plus un nom inconnu).
