# S9 — Évaluation finale sur les 10 sujets de démonstration (Étudiant A)

Semaine 9 · Étudiant A (Signal & IA) · 28/11/2026

Objectif S9 (cahier, section 5) : évaluation finale sur les 10 sujets de démo
(intra- et inter-sujets), graphiques du rapport (précision par configuration, par
modèle, par sujet). Lee2019 (optionnel) n'est pas fait : il demande plusieurs Go
par sujet pour un gain faible face au planning.

## 1. Commandes (depuis `backend/`, après S7)

```powershell
# 1. en ligne, sans calibration, les 10 sujets (T15 final + T12)
python -m scripts.eval_online --all --name s9

# 2. en ligne, calibré (si pas déjà fait en S7)
python -m scripts.calibrate --all

# 3. hors ligne : intra / inter / calibré, configs A B C, 3 modèles, 2 et 3 classes  (~20-40 min)
python -m scripts.final_eval
python -m scripts.final_eval --classes 2 3 5      # optionnel, avec 5 classes

# 4. rapport de tests final
python -m scripts.test_report
```

Si la mémoire manque (config A, 64 canaux) : `python -m scripts.final_eval --configs B C`.

## 2. Les trois protocoles (`scripts/final_eval.py`)

| Protocole | Entraînement | Test | Correspond à |
|---|---|---|---|
| **intra** | 4/5 des essais du sujet de démo | 1/5 restant (5 plis) | « avec calibration complète » (S3/S4) |
| **inter** | 20 sujets d'entraînement (une seule fois par modèle et config) | tous les essais du sujet de démo | démo S6, « sans calibration » |
| **calibré** | 20 sujets + 20 essais du sujet de démo (méthode S7) | les autres essais du sujet | démo finale |

Les sujets de démo n'ont jamais servi à entraîner ni à régler un modèle ; le
script refuse de tourner si un sujet de démo est aussi dans les sujets
d'entraînement.

## 3. Sorties

| Fichier | Contenu |
|---|---|
| `docs/results/s9_final.md` | tableaux par protocole × config × modèle, puis par sujet (avec les colonnes en ligne si les étapes 1 et 2 ont tourné) |
| `docs/results/s9_{intra,inter,calibre}_{k}classes.csv` | une ligne par sujet × modèle × config |
| `docs/results/s9_t15.md`, `s9_t12.md` | T15 et T12 sur les 10 sujets |
| `docs/figures/s9_par_configuration_{k}c.png` | A / B / C, un bâton par modèle, intra et inter |
| `docs/figures/s9_par_modele_{k}c.png` | les 3 modèles en config B, un bâton par protocole |
| `docs/figures/s9_par_sujet_{k}c.png` | les 10 sujets : intra, inter, calibré, en ligne |

Avec les figures S7 (`s7_t10.png`, `s7_t9_2classes.png`) et S8
(`s8_du_signal_au_mouvement.png`), ce sont les graphiques du rapport technique (S10).

## 4. Lire les résultats honnêtement

- La précision **intra** est un plafond : le modèle a vu 80 % des essais de la personne.
- La précision **inter** est ce que fait l'avatar sans calibration, sur une personne inconnue.
- L'écart intra → calibré montre combien les 20 essais de calibration (~2 min) récupèrent.
- En ligne, citer la **précision équilibrée** : « repos » représente la majorité des
  fenêtres, une précision simple serait trompeuse (voir `s6_t15`).

## 5. Résultats (24/12/2026, Riemann, config B, 10 sujets de démo)

| Protocole | 2 classes (hasard 0,50) | 3 classes (hasard 0,33) |
|---|---|---|
| intra | 0,565 | 0,495 |
| inter (sans calibration) | 0,594 | 0,429 |
| calibré (20 essais) | 0,619 | 0,449 |
| en ligne, décision, sans calibration* | n/a | 0,421 |
| en ligne, décision, calibré* | n/a | 0,431 |

\* Précision équilibrée, mesurée après la fin de la calibration.

- La précision est **très variable selon la personne** : S072 atteint 0,95 en intra
  2 classes, la plupart des autres sont proches du hasard. S072 est donc le sujet le plus
  lisible pour la démo, mais il n'est pas représentatif ; le dire à la soutenance.
- En ligne, la calibration n'apporte presque rien en 3 classes (+0,5 point en brut).
- Avec 10 sujets et ~45 essais chacun, les écarts de quelques points entre modèles ou
  configurations ne sont pas significatifs.

## 6. Modèle en ligne adaptatif (25/12/2026)

Le modèle en direct est maintenant `models/online_adaptatif_A_3c.joblib`
(`handmind/adaptive.py`, entraîné par `python -m scripts.train_adaptive`).
Précision équilibrée des décisions en direct, 3 classes, hasard = 0,33 :

| Personnes jamais vues | Ancien modèle | Modèle adaptatif | Améliorées |
|---|---|---|---|
| 18 sujets d'entraînement gardés de côté | 0,430 | **0,563** | 18/18 |
| 10 sujets de démo (notés une seule fois) | 0,421 | **0,520** | 10/10 |

Ce qui change : le centre de la personne est appris en continu, sans étiquette et
avec le passé seulement ; 95 sujets d'entraînement au lieu de 20 ; 64 canaux
(config A) au lieu de 17 ; fenêtre de 2 s ; moyenne sur 5 décisions.

Contre le sur-apprentissage : réglages choisis sur 72 sujets d'entraînement,
vérifiés sur 23 autres, puis une seule mesure sur les sujets de démo.

Limites :
- le cahier prévoit une fenêtre de 1 s : l'écart est volontaire (environ 9 points par fenêtre
  sur les sujets de réglage) et l'avatar réagit plus lentement ;
- T15 : écart moyen 2,9 points, mais S106 est à 5,1 (seuil 5) ;
- 80 % en moyenne n'est pas atteint : S072 est à 0,74, S076 à 0,38 ;
- « repos » = 67 % des fenêtres notées : la précision simple (0,586) reste sous
  celle d'un modèle qui répondrait toujours « repos ». Citer la précision équilibrée.
- les sections 1 à 5 (hors ligne, config B, calibration) décrivent les anciens modèles.

L'écran Godot ne note plus les fenêtres qui mélangent deux mouvements (gris), comme T15.

## 7. Vérification des réglages arbitraires (25/12/2026)

Chaque réglage choisi « à la main » a été testé sur les 72 sujets d'entraînement de
réglage (essais de 2 s, jamais sur la personne testée), puis le résultat final a été
vérifié sur les 23 sujets gardés de côté. Ces 23 sujets avaient déjà servi une fois à
vérifier la première version (section 6), jamais à choisir un réglage.

| Réglage | Testé | Effet | Décision |
|---|---|---|---|
| Bande 8-30 Hz | mu (8-13) et bêta (13-30) séparés puis additionnés | +1,7 ± 0,6 | **changé** |
| | 7-35 Hz ; mu seul ; bêta seul | -0,1 ; -4,9 ; -0,6 | rejeté |
| | retards entre électrodes (8-30 et 4-40 Hz) | -3,1 ; -3,6 | rejeté |
| Régularisation C = 1e-4 | 1e-5, 3e-5, 3e-4, 1e-3 | +0,1 ; +0,7 ; -1,4 ; -3,4 | **3e-5** |
| Tirage au hasard des « repos » | tout garder | -0,1 ± 0,3 | inchangé |
| Amplitude propre à chaque personne | normaliser | 0,0 ± 0,3 | rejeté |
| Classifieur linéaire | noyau RBF | pas de gain | rejeté |
| Seuil 0,40, moyenne sur 5 | seuil retiré, moyenne sur 3 (en direct) | +1,4 à +2,1 | **0,35 et 3** |
| Vote sur 3 | sans vote | pas de gain net avec la moyenne sur 3 | gardé (cahier) |
| Aucun apprentissage personnel | calibration sur R04 (~2 min) | +2,6 ± 1,7 | **ajouté** |

La calibration part des poids appris sur les autres personnes et s'en éloigne peu.
Sa constante de base n'est pas réapprise : la laisser libre faisait perdre 4 points.

Résultats en direct, précision équilibrée, 3 classes (hasard 0,33). Sur chaque ligne,
les modèles sont notés sur les mêmes enregistrements :

| Personnes | Version section 6 | Nouveau, sans calibration | Nouveau, calibré 2 min |
|---|---|---|---|
| 23 sujets gardés de côté (R08, R12) | 0,566 | 0,588 | **0,619** |
| 10 sujets de démo, six runs | 0,520 | 0,524 | |
| 10 sujets de démo, sans R04 | 0,504 | 0,505 | **0,543** |

À dire honnêtement :
- sur les 10 sujets de démo, le gain **sans** calibration est presque nul ; il vient de
  la calibration. S072 atteint 0,82 une fois calibré, mais S076 reste au hasard (0,33) ;
- les sujets de démo ont été notés deux fois (sections 6 et 7), sans servir à choisir ;
- T15 échoue : 4,0 points en moyenne, mais 5 sujets sur 10 dépassent 5 (`results/s9_t15.md`). Le direct est souvent *meilleur* que le hors
  ligne. Le centre hors ligne est maintenant calculé sur tout l'enregistrement, comme
  à l'entraînement (avant : fenêtres d'essais seulement) ; cela ne change pas le direct ;
- le modèle calibré n'est utilisé que si R04 n'est pas rejoué. Dans Godot, choisir
  « R08 + R12 (calibrated on R04) ». Avec R04, le pont prend le modèle général.

Refaire : `python -m scripts.train_adaptive`, puis `python -m scripts.calibrate_adaptive --all`,
puis `python -m scripts.eval_online --all --name s9` et
`python -m scripts.eval_online --all --calibrated --name s9_calibre`.
