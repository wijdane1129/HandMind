# S9 - Évaluation finale sur les 10 sujets de démonstration

Les 10 sujets de démo ont été mis de côté en semaine 1 et n'ont jamais servi à entraîner ni à régler un modèle. Moyenne ± écart-type sur les sujets ; « > hasard » = nombre de sujets au-dessus du seuil de hasard binomial (p < 0,05).

- **intra** : validation croisée 5 plis sur le sujet lui-même (avec calibration complète) ;
- **inter** : modèle entraîné sur 20 sujets d'entraînement, testé sur le sujet de démo (sans calibration) ;
- **calibré** : inter + 20 essais du sujet (méthode S7 `recentrage_pooled`, Riemann), testé sur les autres essais.

## 2 classes (main_gauche, main_droite) — hasard 0.50

| Protocole | Config | Modèle | Précision | Kappa | > hasard |
|---|---|---|---|---|---|
| intra | A | csp_lda | 0.559 ± 0.136 | 0.108 | 1/10 |
| intra | A | riemann | 0.580 ± 0.139 | 0.161 | 2/10 |
| intra | A | fbcsp_svm | 0.556 ± 0.093 | 0.102 | 1/10 |
| inter | A | csp_lda | 0.614 ± 0.146 | 0.227 | 2/10 |
| inter | A | riemann | 0.585 ± 0.113 | 0.173 | 1/10 |
| inter | A | fbcsp_svm | 0.492 ± 0.096 | -0.009 | 1/10 |
| calibre | A | riemann | 0.608 ± 0.117 | 0.217 | 1/10 |
| intra | B | csp_lda | 0.588 ± 0.153 | 0.172 | 4/10 |
| intra | B | riemann | 0.565 ± 0.151 | 0.134 | 2/10 |
| intra | B | fbcsp_svm | 0.544 ± 0.190 | 0.093 | 3/10 |
| inter | B | csp_lda | 0.659 ± 0.128 | 0.306 | 3/10 |
| inter | B | riemann | 0.594 ± 0.089 | 0.187 | 2/10 |
| inter | B | fbcsp_svm | 0.537 ± 0.079 | 0.068 | 1/10 |
| calibre | B | riemann | 0.619 ± 0.119 | 0.236 | 2/10 |
| intra | C | csp_lda | 0.583 ± 0.153 | 0.165 | 2/10 |
| intra | C | riemann | 0.583 ± 0.145 | 0.163 | 2/10 |
| intra | C | fbcsp_svm | 0.569 ± 0.164 | 0.142 | 2/10 |
| inter | C | csp_lda | 0.603 ± 0.143 | 0.217 | 3/10 |
| inter | C | riemann | 0.606 ± 0.135 | 0.223 | 3/10 |
| inter | C | fbcsp_svm | 0.575 ± 0.086 | 0.159 | 4/10 |
| calibre | C | riemann | 0.645 ± 0.112 | 0.288 | 2/10 |

### Par sujet (riemann, config B)

| Sujet | intra | inter | calibre |
|---|---|---|---|
| S009 | 0.47 | 0.56 | 0.46 |
| S010 | 0.64 | 0.53 | 0.53 |
| S021 | 0.53 | 0.53 | 0.62 |
| S044 | 0.56 | 0.64 | 0.64 |
| S065 | 0.58 | 0.56 | 0.58 |
| S072 | 0.95 | 0.81 | 0.90 |
| S076 | 0.52 | 0.50 | 0.61 |
| S087 | 0.44 | 0.60 | 0.56 |
| S103 | 0.42 | 0.58 | 0.59 |
| S106 | 0.53 | 0.62 | 0.70 |

## 3 classes (repos, main_gauche, main_droite) — hasard 0.33

| Protocole | Config | Modèle | Précision | Kappa | > hasard |
|---|---|---|---|---|---|
| intra | A | csp_lda | 0.495 ± 0.166 | 0.243 | 7/10 |
| intra | A | riemann | 0.541 ± 0.157 | 0.313 | 9/10 |
| intra | A | fbcsp_svm | 0.484 ± 0.166 | 0.225 | 5/10 |
| inter | A | csp_lda | 0.445 ± 0.124 | 0.167 | 5/10 |
| inter | A | riemann | 0.437 ± 0.102 | 0.155 | 6/10 |
| inter | A | fbcsp_svm | 0.396 ± 0.070 | 0.094 | 2/10 |
| calibre | A | riemann | 0.474 ± 0.125 | 0.211 | 5/10 |
| intra | B | csp_lda | 0.461 ± 0.167 | 0.193 | 4/10 |
| intra | B | riemann | 0.495 ± 0.148 | 0.242 | 6/10 |
| intra | B | fbcsp_svm | 0.518 ± 0.171 | 0.277 | 7/10 |
| inter | B | csp_lda | 0.451 ± 0.157 | 0.177 | 4/10 |
| inter | B | riemann | 0.429 ± 0.094 | 0.144 | 5/10 |
| inter | B | fbcsp_svm | 0.401 ± 0.091 | 0.101 | 2/10 |
| calibre | B | riemann | 0.449 ± 0.138 | 0.173 | 4/10 |
| intra | C | csp_lda | 0.478 ± 0.128 | 0.217 | 7/10 |
| intra | C | riemann | 0.471 ± 0.135 | 0.211 | 7/10 |
| intra | C | fbcsp_svm | 0.443 ± 0.162 | 0.168 | 5/10 |
| inter | C | csp_lda | 0.426 ± 0.128 | 0.138 | 3/10 |
| inter | C | riemann | 0.448 ± 0.135 | 0.172 | 4/10 |
| inter | C | fbcsp_svm | 0.377 ± 0.038 | 0.065 | 0/10 |
| calibre | C | riemann | 0.460 ± 0.132 | 0.190 | 6/10 |

### Par sujet (riemann, config B)

| Sujet | intra | inter | calibre | en ligne (sans calibration) | en ligne (calibré) |
|---|---|---|---|---|---|
| S009 | 0.38 | 0.37 | 0.28 | 0.32 | 0.30 |
| S010 | 0.46 | 0.40 | 0.42 | 0.44 | 0.45 |
| S021 | 0.48 | 0.44 | 0.37 | 0.43 | 0.37 |
| S044 | 0.46 | 0.44 | 0.53 | 0.45 | 0.49 |
| S065 | 0.40 | 0.40 | 0.41 | 0.45 | 0.44 |
| S072 | 0.86 | 0.67 | 0.76 | 0.63 | 0.68 |
| S076 | 0.43 | 0.33 | 0.32 | 0.34 | 0.32 |
| S087 | 0.36 | 0.35 | 0.40 | 0.36 | 0.35 |
| S103 | 0.49 | 0.45 | 0.45 | 0.37 | 0.42 |
| S106 | 0.63 | 0.44 | 0.55 | 0.42 | 0.50 |

Colonnes *en ligne* : précision **équilibrée** des décisions de l'avatar (fenêtres de 1 s rejouées, après seuil et vote), fichiers `s9_t15.csv` et `s7_calibration_en_ligne_*.csv`.
