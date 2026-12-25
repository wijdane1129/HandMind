# S9 - T12 : temps de traitement (fenêtre reçue -> décision)

29646 décisions sur 10 sujets, modèle `riemann_adaptatif_calibre` config A (64 canaux).
Mesure : du moment où le morceau de signal arrive au classifieur jusqu'à la décision prête (filtre causal + modèle + vote).

| Médiane | 95e centile | Max | Critère | Résultat |
|---|---|---|---|---|
| 15.9 ms | 23.3 ms | 282.6 ms | < 200 ms / < 300 ms | OK |

Hors de cette mesure : la fenêtre elle-même (2 s de signal à attendre), le retard du filtre causal (~30-80 ms) et le vote (jusqu'à 0,5 s). Le trajet pont -> Godot est mesuré par l'Étudiant B (T13).
