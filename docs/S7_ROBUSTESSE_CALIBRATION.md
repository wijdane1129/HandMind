# S7 — Robustesse, calibration courte, 3 ou 5 classes (Étudiant A)

Semaine 7 · Étudiant A (Signal & IA) · 28/11/2026

Objectif S7 (cahier, section 5) : tests de robustesse (T10), calibration courte
d'un nouveau sujet avec 20 essais (T9, partie 2), décider s'il faut revenir à
3 classes.

## 1. Commandes (depuis `backend/`, dans cet ordre)

```powershell
# T10 - robustesse (95 sujets d'entraînement, 2 classes, Riemann, config B) ~8 min
python -m scripts.robustness
python -m scripts.robustness --classes 3            # optionnel

# T9 - calibration courte (LOSO sur 95 sujets + 20 essais du sujet laissé de côté) ~40 min
python -m scripts.evaluate_calibration
python -m scripts.evaluate_calibration --n-calib 10 20 40   # optionnel : courbe d'apprentissage

# 3 ou 5 classes : il faut T7 (5 classes intra-sujet) si s4_5classes.csv n'existe pas
python -m scripts.evaluate --classes 5
python -m scripts.choose_classes

# Modèles calibrés en ligne pour les 10 sujets de démo (pour la démo et S9)
python -m scripts.calibrate --all
```

Sorties : `docs/results/s7_t10.md`, `s7_t9_2classes.md`, `s7_choix_classes.md`,
`s7_calibration_en_ligne_3c.md`, figures `docs/figures/s7_*.png`,
modèles `models/calib_S0xx_riemann_B_3c.joblib`.

## 2. T10 — Robustesse (`handmind/robustness.py`)

Le modèle est entraîné sur les essais **propres** (plis d'entraînement), puis les
**mêmes** essais de test sont notés propres et perturbés. Perte = précision
propre − précision perturbée. Critère : perte ≤ 10 points.

| Perturbation | Niveaux testés | Niveau nominal (verdict) |
|---|---|---|
| Bruit blanc | RSB 20, 10, 5, 0 dB | 5 dB |
| Clignements (15/min, 0,3 s) | 100, 150, 200 µV à Fp1/Fp2 | 150 µV |
| Électrode perdue (signal plat) | C3, Cz, C4 (+ variante « réparée » par ses voisines) | C3, Cz, C4 |

Point clé : dans la réalité, l'artefact s'ajoute **avant** le filtre 8–30 Hz.
Les époques sauvegardées sont déjà filtrées ; comme le filtre est linéaire,
`filtre(propre + artefact) = époque sauvegardée + filtre(artefact)`. On filtre donc
seulement l'artefact. Un clignement est surtout sous 4 Hz : le filtre en enlève
l'essentiel, et la config B (cortex moteur) n'a pas d'électrode frontale (FC : 15 %
du clignement, C : 8 %).

**Correction (électrode perdue).** Une électrode plate rend la matrice de covariance
presque singulière ; le logarithme de l'espace tangent en fait une énorme fausse
caractéristique (perte de 11 points sans C4). `models.fill_dead_channels` remplace la
ligne de l'électrode par ce que la covariance moyenne du modèle prédit à partir des
autres : elle n'apporte plus aucun indice. Actif hors ligne **et** en ligne, sans
réentraînement par électrode.

| Perturbation (95 sujets) | Perte | T10 |
|---|---|---|
| Clignements 150 µV | 0,0 pt | OK |
| C3 / Cz / C4 perdue | 0,6 / 0,4 / 1,6 pt | OK |
| Bruit blanc 5 dB | 11,6 pts | **ÉCHEC** (seuil 10) |

Bruit : piste testée et rejetée, régulariser davantage la covariance. La perte passe
sous 10 points, mais seulement parce que la précision **propre** baisse.

## 3. T9 — Calibration courte (`handmind/calibration.py`)

Protocole : leave-one-subject-out sur les 95 sujets d'entraînement (les 20 premiers,
utilisés en S3/S4, sont plus difficiles que la moyenne : 58 % contre 62 % pour les autres).
Pour chaque sujet « nouveau », 20 essais étiquetés (10 par classe) servent à la
calibration, **tous les autres** au test. 5 tirages des 20 essais, moyenne par
sujet. Toutes les méthodes sont notées sur les mêmes essais de test.

| Méthode | Ce qu'elle fait |
|---|---|
| `sans_calibration` | modèle des autres sujets tel quel (= LOSO de S4) |
| `calibration_seule` | Riemann entraîné uniquement sur les 20 essais |
| `pooled` | autres sujets + 20 essais (pondérés) |
| `recentrage` | chaque personne est recentrée sur sa moyenne de covariance ; celle du nouveau sujet vient des 20 essais, **sans leurs étiquettes** |
| **`recentrage_pooled`** | recentrage + les 20 essais étiquetés ajoutés (pondérés) — **méthode principale** |

Pourquoi le recentrage : crâne, cerveau et position des électrodes changent d'une
personne à l'autre, ce qui décale **toutes** ses matrices de covariance dans la
même direction. Retirer la moyenne de chaque personne enlève ce décalage, la
différence gauche/droite reste (Zanini et al., 2018, IEEE TBME).

Méthode principale fixée **avant** l'évaluation : `recentrage_pooled`. Le premier poids
des 20 essais (autant que tous les autres sujets réunis) les surapprenait : gain de
+2,5 points seulement. Le poids actuel (`config.CALIB_SOURCE_SHARE = 0.03`) a été choisi
sur les 20 premiers sujets d'entraînement et vérifié sur les 75 autres (+4,5 points).
Les sujets de démo n'ont pas été utilisés.

Critère T9 : 2 classes ≥ 60 % sans calibration ; gain de la calibration ≥ +5 points.

Résultat (95 sujets) : **61,4 %** sans calibration (OK), gain **+4,7 points**, 64/95 sujets
améliorés (ÉCHEC de peu).

## 4. Calibration en ligne des sujets de démo (`scripts/calibrate.py`)

Comme dans une vraie séance : les **20 premiers essais** (dans l'ordre du temps)
du sujet de démo servent à la calibration, la suite est la partie « jeu ».

- Le modèle calibré est un modèle en ligne normal : le pont le charge avec `--modele`.
- `eval_online` ne note que les fenêtres **après** la fin de la calibration
  (`calib_end_s` est enregistré dans le modèle).
- Le script affiche les runs libres (non utilisés pour la calibration), à rejouer
  avec le lecteur :

```powershell
python -m scripts.calibrate --subject 9
python reader/lecteur.py --sujet 9 --runs 8 12 --attendre          # runs affichés par le script
python -m handmind.server.pont_classifieur --modele ..\models\calib_S009_riemann_B_3c.joblib
```

`.gitignore` : exception `!models/calib_*.joblib` pour que B puisse lancer la démo calibrée.

## 5. 3 ou 5 classes (`scripts/choose_classes.py`)

Règle de priorité du cahier, rendue mesurable : on garde 5 classes seulement si
**T7 ≥ 40 %** (5 classes intra-sujet, config B) **et** si la précision équilibrée
en ligne atteint **≥ 1,5 × le hasard** (0,30 en 5 classes). Sinon : 3 classes.

T7 est réussi (46,1 %), mais en ligne, même calibrées, les 5 classes donnent une
précision équilibrée des décisions de 0,253 (1,27 × le hasard) → **3 classes** (repos, main gauche, main
droite). `config.ONLINE_CLASSES` est passé à **3** : `train --online`, `eval_online`
et le pont utilisent maintenant le modèle 3 classes par défaut. Le modèle 5 classes
reste utilisable avec `--modele`.

Vérifié avec `evaluate --classes 5` et `calibrate --all --classes 5` : la calibration
ne sauve pas les 5 classes.

## 6. Fichiers

**Nouveaux** : `handmind/robustness.py`, `handmind/calibration.py`,
`scripts/robustness.py`, `scripts/evaluate_calibration.py`, `scripts/calibrate.py`,
`scripts/choose_classes.py`, `tests/test_s7.py` (22 tests).

**Modifiés** : `config.py` (constantes S7–S9, `ONLINE_CLASSES = 3`),
`scripts/train.py` (fenêtres en ligne par sujet), `scripts/eval_online.py`
(`skip_before` pour ne pas noter la calibration, option `--name`).
