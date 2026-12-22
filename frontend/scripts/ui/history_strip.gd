extends Control
# Historique des décisions (Étape 8) : une pastille par décision.
# vert = juste, rouge = fausse, gris = vraie classe inconnue. La plus récente est en dernier.

const ThemeHM := preload("res://scripts/ui/theme_handmind.gd")

const TAILLE := 10.0
const ESPACE := 3.0
const N_MAX := 200            # décisions gardées en mémoire

var resultats: Array = []     # 1 = juste, 0 = fausse, -1 = vraie classe inconnue
var n_juste := 0              # cumul sur toute la séance
var n_connues := 0


func _init() -> void:
	clip_contents = true
	custom_minimum_size = Vector2(0, 60)


func ajouter(resultat: int) -> void:
	resultats.append(resultat)
	if resultats.size() > N_MAX:
		resultats.pop_front()
	if resultat >= 0:
		n_connues += 1
		n_juste += resultat
	queue_redraw()


# Précision sur les n dernières décisions dont la vraie classe est connue (-1 si aucune).
func precision_glissante(n: int = 60) -> float:
	var vus := 0
	var ok := 0
	var i := resultats.size() - 1
	while i >= 0 and vus < n:
		if resultats[i] >= 0:
			vus += 1
			ok += int(resultats[i])
		i -= 1
	if vus == 0:
		return -1.0
	return float(ok) / float(vus)


# Précision depuis le début de la séance (-1 si aucune).
func precision_totale() -> float:
	if n_connues == 0:
		return -1.0
	return float(n_juste) / float(n_connues)


func _draw() -> void:
	var pas := TAILLE + ESPACE
	var colonnes := maxi(1, int((size.x + ESPACE) / pas))
	var lignes_max := maxi(1, int((size.y + ESPACE) / pas))
	var debut := maxi(0, resultats.size() - colonnes * lignes_max)
	for idx in range(debut, resultats.size()):
		var pos := idx - debut
		var col := pos % colonnes
		var lig := floori(float(pos) / float(colonnes))
		var couleur: Color = Color("3b4a63")
		match int(resultats[idx]):
			1:
				couleur = ThemeHM.VERT
			0:
				couleur = ThemeHM.ROUGE
		draw_rect(Rect2(col * pas, lig * pas, TAILLE, TAILLE), couleur)
