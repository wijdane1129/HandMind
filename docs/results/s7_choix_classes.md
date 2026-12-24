# S7 - 3 ou 5 classes ?

Règle de priorité du cahier (section 5) : une démo à 3 états qui marche vaut mieux qu'une démo à 5 états qui ne marche pas. Critères fixés en S7 : T7 ≥ 40 % **et** précision en ligne ≥ 1.5 × le hasard.

- T7 (5 classes intra-sujet, config B) : 0.461 ≥ 0.40 -> OK
- En ligne, 5 classes (précision équilibrée des décisions) : 0.253 soit 1.27 × le hasard (< 1.5 ×) -> ÉCHEC
- Pour information, en ligne 3 classes : 0.431 soit 1.29 × le hasard.

## Décision : **3 classes** (repos, main gauche, main droite)

Sources :
- T7 : `s4_5classes.csv`
- en ligne 5 classes : `s7_calibration_en_ligne_5c.csv`
- en ligne 3 classes : `s7_calibration_en_ligne_3c.csv`

À reporter dans `config.ONLINE_CLASSES` (actuellement 3). Les deux modèles restent disponibles : le pont peut toujours être lancé en 5 classes avec `--modele`.
