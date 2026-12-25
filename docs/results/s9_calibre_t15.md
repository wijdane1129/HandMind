# S9 - T15 : précision en ligne vs hors ligne

Modèle `riemann_adaptatif_calibre`, config A, 3 classes (repos, main_gauche, main_droite), entraîné sur 95 sujets d'entraînement.
Seuil 0.35, vote sur 3. Hasard : 0.33.

Même modèle, fenêtres de 2 s dans la même zone (0,5-4 s après la consigne). Critère T15 : écart hors ligne / en ligne (brut) ≤ 5 points.

| Sujet | Fenêtres | Hors ligne | En ligne (brut) | En ligne (décision) | Écart | T15 |
|---|---|---|---|---|---|---|
| S009 | 651 | 0.512 | 0.429 | 0.455 | 8.3 pts | ÉCHEC |
| S010 | 651 | 0.614 | 0.594 | 0.578 | 2.0 pts | OK |
| S021 | 651 | 0.595 | 0.610 | 0.610 | 1.5 pts | OK |
| S044 | 651 | 0.564 | 0.539 | 0.602 | 2.5 pts | OK |
| S065 | 651 | 0.705 | 0.759 | 0.751 | 5.4 pts | ÉCHEC |
| S072 | 656 | 0.750 | 0.767 | 0.762 | 1.7 pts | OK |
| S076 | 656 | 0.421 | 0.422 | 0.418 | 0.1 pts | OK |
| S087 | 651 | 0.464 | 0.525 | 0.553 | 6.1 pts | ÉCHEC |
| S103 | 651 | 0.583 | 0.594 | 0.608 | 1.1 pts | OK |
| S106 | 651 | 0.700 | 0.687 | 0.682 | 1.3 pts | OK |
| **Moyenne** | | 0.591 | 0.593 | 0.602 | 3.0 pts | ÉCHEC |

## Précision équilibrée (moyenne des rappels par classe)

« repos » représente 71 % des fenêtres notées : un modèle qui répond toujours « repos » aurait déjà 71 % de précision simple. La précision équilibrée corrige cela : hasard = 0.33 quelles que soient les proportions.

| Sujet | Hors ligne | En ligne (brut) | En ligne (décision) | Kappa (décision) |
|---|---|---|---|---|
| S009 | 0.418 | 0.378 | 0.393 | 0.081 |
| S010 | 0.638 | 0.637 | 0.606 | 0.318 |
| S021 | 0.476 | 0.464 | 0.510 | 0.230 |
| S044 | 0.557 | 0.548 | 0.606 | 0.322 |
| S065 | 0.680 | 0.650 | 0.634 | 0.477 |
| S072 | 0.803 | 0.808 | 0.817 | 0.573 |
| S076 | 0.352 | 0.370 | 0.327 | 0.012 |
| S087 | 0.384 | 0.400 | 0.420 | 0.120 |
| S103 | 0.508 | 0.501 | 0.519 | 0.259 |
| S106 | 0.637 | 0.605 | 0.599 | 0.407 |
| **Moyenne** | 0.545 | 0.536 | 0.543 | 0.280 |

- *brut* : classe la plus probable de chaque fenêtre ; *décision* : après seuil de confiance et vote majoritaire (ce que joue l'avatar).
- Les sujets de démo ne sont jamais vus à l'entraînement : chaque modèle est calibré sur le run R04 du sujet, qui n'est pas noté.
