extends VBoxContainer
# Barres de probabilité (Étape 8) : une ligne par classe reçue dans "probas".
# Les lignes se construisent à partir des clés du message : 3 classes aujourd'hui, 5 demain.

const ThemeHM := preload("res://scripts/ui/theme_handmind.gd")

const NOMS := {
	"repos": "Rest",
	"main_gauche": "Left Hand",
	"main_droite": "Right Hand",
	"deux_mains": "Both Hands",
	"deux_pieds": "Both Feet",
}

var lignes := {}   # classe -> {"barre": ProgressBar, "pct": Label, "nom": Label}
var style_actif: StyleBoxFlat
var style_normal: StyleBoxFlat


func _init() -> void:
	add_theme_constant_override("separation", 6)
	style_actif = ThemeHM.boite(ThemeHM.CYAN, Color.TRANSPARENT, 4, 0, 0)
	style_normal = ThemeHM.boite(Color("3b5b85"), Color.TRANSPARENT, 4, 0, 0)
	var attente := Label.new()
	attente.text = "Waiting for probabilities…"
	attente.theme_type_variation = "Secondaire"
	add_child(attente)


# probas : {"repos": 0.18, "main_gauche": 0.11, ...}. La barre la plus haute est mise en avant.
func maj(probas: Dictionary) -> void:
	if probas.is_empty():
		return
	if not _memes_classes(probas):
		_reconstruire(probas.keys())
	var meilleure := ""
	var pmax := -1.0
	for c in probas:
		if float(probas[c]) > pmax:
			pmax = float(probas[c])
			meilleure = str(c)
	for c in lignes:
		var p := float(probas.get(c, 0.0))
		var l: Dictionary = lignes[c]
		var actif: bool = (c == meilleure)
		l["barre"].value = p * 100.0
		l["pct"].text = "%d %%" % int(round(p * 100.0))
		l["barre"].add_theme_stylebox_override("fill", style_actif if actif else style_normal)
		l["nom"].add_theme_color_override("font_color", Color.WHITE if actif else ThemeHM.TEXTE_2)


func _memes_classes(probas: Dictionary) -> bool:
	if lignes.size() != probas.size():
		return false
	for c in probas:
		if not lignes.has(c):
			return false
	return true


func _reconstruire(classes: Array) -> void:
	for enfant in get_children():
		enfant.queue_free()
	lignes.clear()
	# ordre stable : celui de Bus.CLASSES, puis les classes inconnues
	var ordre: Array = []
	for c in Bus.CLASSES:
		if c in classes:
			ordre.append(c)
	for c in classes:
		if not (c in ordre):
			ordre.append(c)
	for c in ordre:
		var ligne := HBoxContainer.new()
		ligne.add_theme_constant_override("separation", 8)

		var nom := Label.new()
		nom.text = str(NOMS.get(c, c))
		nom.custom_minimum_size = Vector2(92, 0)
		nom.theme_type_variation = "Secondaire"

		var barre := ProgressBar.new()
		barre.show_percentage = false
		barre.max_value = 100.0
		barre.custom_minimum_size = Vector2(0, 10)
		barre.size_flags_horizontal = Control.SIZE_EXPAND_FILL
		barre.size_flags_vertical = Control.SIZE_SHRINK_CENTER

		var pct := Label.new()
		pct.text = "0 %"
		pct.custom_minimum_size = Vector2(44, 0)
		pct.horizontal_alignment = HORIZONTAL_ALIGNMENT_RIGHT
		pct.theme_type_variation = "Secondaire"

		ligne.add_child(nom)
		ligne.add_child(barre)
		ligne.add_child(pct)
		add_child(ligne)
		lignes[c] = {"barre": barre, "pct": pct, "nom": nom}
