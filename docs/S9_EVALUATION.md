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
