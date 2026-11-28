# S8 — Message « étapes » pour la vue « du signal au mouvement »

Proposition de l'Étudiant A pour le **protocole v1.3** (à reporter par l'Étudiant B
dans `protocole_json.md`). Les messages de prédiction et d'état ne changent pas :
Godot ignore déjà les champs et types inconnus, donc rien ne casse si la vue
n'est pas encore prête.

## 1. Lancer

```powershell
python -m handmind.server.pont_classifieur --etapes                 # une étape par décision (4/s)
python -m handmind.server.pont_classifieur --etapes --etapes-tous 2 # une décision sur 2 (2/s)
```

Sans le pont (pour développer la vue) : `python -m scripts.export_steps --subject 9`
écrit un exemple réel dans `docs/results/s8_etapes_S009.json` ; avec `--tout`,
toutes les fenêtres d'un sujet dans `data/etapes/S009.jsonl` (une ligne `etapes`
puis une ligne prédiction, à rejouer dans Godot ligne par ligne).

## 2. Format

Envoyé **juste avant** le message de prédiction de même `numero`.

```json
{
  "type": "etapes",
  "numero": 412,
  "t": 1794865443.14,
  "canaux": ["C3", "Cz", "C4"],
  "fs": 160.0,
  "brut":   [[12.3, 11.8, "... 160 valeurs (µV)"], ["Cz ..."], ["C4 ..."]],
  "filtre": [[ 3.1,  2.7, "... 160 valeurs (µV)"], ["Cz ..."], ["C4 ..."]],
  "puissance": {
    "C3": {"mu": 4.21, "beta": 1.03, "mu_variation_pct": -38.5, "beta_variation_pct": -12.0},
    "Cz": {"mu": 5.10, "beta": 1.20, "mu_variation_pct":  -3.1, "beta_variation_pct":   2.4},
    "C4": {"mu": 6.80, "beta": 1.41, "mu_variation_pct":   4.7, "beta_variation_pct":   1.9}
  },
  "probas": {"repos": 0.18, "main_gauche": 0.11, "main_droite": 0.71},
  "seuil": 0.4,
  "classe_fenetre": "main_droite",
  "votes": ["repos", "main_droite", "main_droite"],
  "classe": "main_droite",
  "confiance": 0.62
}
```

| Champ | Description | Étape du cahier (section 7) |
|---|---|---|
| `brut` | dernière seconde de signal, avant filtre, µV, une liste par canal | 1. signal brut |
| `filtre` | même fenêtre après le filtre causal 8–30 Hz + notch 60 Hz | 2–3. filtrage, fenêtre |
| `puissance.<canal>.mu` / `beta` | puissance 8–12 Hz / 13–30 Hz de la fenêtre (µV²) | 4. caractéristiques |
| `…_variation_pct` | écart (%) à la puissance « habituelle » (moyenne glissante sur ~10 s). **Négatif = désynchronisation** : imaginer la main droite baisse le mu sur C3 | 4. caractéristiques |
| `probas` | probabilité de chaque classe **du modèle** (3 classes depuis S7 ; 5 si le pont tourne avec le modèle 5 classes) | 5. classification |
| `seuil` | seuil de confiance : sous le seuil, la fenêtre compte comme `repos` | 6. décision |
| `classe_fenetre` | classe de CETTE fenêtre après le seuil | 6. décision |
| `votes` | les 3 dernières `classe_fenetre` (vote majoritaire) | 6. décision |
| `classe`, `confiance` | décision finale (identique au message de prédiction) | 6. mouvement |

Taille : ~10 ko par message (3 canaux × 160 × 2 signaux), soit ~40 ko/s à 4 messages/s :
aucun problème en local. Si l'affichage rame, `--etapes-tous 2` ou `4`.

## 3. Suggestions pour la vue Godot

- Trois tracés empilés (C3, Cz, C4) : brut en gris clair, filtré par-dessus.
- Sous chaque électrode, une barre `mu_variation_pct` (rouge si < −20 %) : c'est la
  « baisse » qui trahit la main imaginée (C3 ↔ main droite, C4 ↔ main gauche).
- Barres horizontales des `probas` avec une ligne verticale au `seuil`.
- Trois pastilles pour `votes`, puis la décision → l'avatar.
- Taille du texte et des tracés : à vérifier sur les deux tailles d'écran (cahier S8).
