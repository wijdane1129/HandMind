extends Control
# Tracé EEG défilant (Étape 7) : une voie par canal, le plus récent à droite.
# Usage : var plot := EegPlot.new() ; Bus.eeg_recu.connect(plot.pousser)

const ThemeHM := preload("res://scripts/ui/theme_handmind.gd")

const DUREE_S := 4.0       # secondes affichées
const N_MAX := 640         # 160 Hz x 4 s
const MARGE_G := 34.0      # place pour les noms de canaux

var echelle_uv := 50.0     # amplitude (µV) qui remplit presque une demi-voie
var noms: Array = ["C3", "Cz", "C4"]
var tampons: Array = []    # un PackedFloat32Array par canal
var a_redessiner := false


func _init() -> void:
	clip_contents = true
	custom_minimum_size = Vector2(0, 120)


func pousser(d: Dictionary) -> void:
	var sig: Array = d.get("filtre", d.get("brut", []))
	if sig.is_empty():
		return
	if d.has("canaux"):
		noms = d["canaux"]
	while tampons.size() < sig.size():
		tampons.append(PackedFloat32Array())
	for k in sig.size():
		var buf: PackedFloat32Array = tampons[k]
		buf.append_array(PackedFloat32Array(sig[k]))
		if buf.size() > N_MAX:
			buf = buf.slice(buf.size() - N_MAX)
		tampons[k] = buf
	a_redessiner = true


func _process(_delta: float) -> void:
	# on redessine au plus une fois par image, même si 20 paquets arrivent
	if a_redessiner:
		a_redessiner = false
		queue_redraw()


func _draw() -> void:
	var police := ThemeDB.fallback_font
	if tampons.is_empty():
		draw_string(police, Vector2(MARGE_G, size.y * 0.5), "Waiting for EEG signal…",
			HORIZONTAL_ALIGNMENT_LEFT, -1, 13, ThemeHM.TEXTE_2)
		return

	var n_voies := tampons.size()
	var h_voie := size.y / n_voies
	var largeur := size.x - MARGE_G - 4.0
	for k in n_voies:
		var y0 := h_voie * (k + 0.5)
		draw_line(Vector2(MARGE_G, y0), Vector2(size.x, y0), ThemeHM.BORDURE, 1.0)
		var nom := str(noms[k]) if k < noms.size() else "Ch%d" % (k + 1)
		draw_string(police, Vector2(2.0, y0 + 4.0), nom,
			HORIZONTAL_ALIGNMENT_LEFT, -1, 12, ThemeHM.TEXTE_2)

		var buf: PackedFloat32Array = tampons[k]
		var n := buf.size()
		if n < 2:
			continue
		var pas := maxi(1, int(float(n) / largeur))   # sous-échantillonnage si trop dense
		var pts := PackedVector2Array()
		var i := n - 1
		while i >= 0:
			var x := MARGE_G + largeur * (1.0 - float(n - 1 - i) / float(N_MAX - 1))
			var y := y0 - clampf(buf[i] / echelle_uv, -1.0, 1.0) * h_voie * 0.45
			pts.append(Vector2(x, y))
			i -= pas
		draw_polyline(pts, ThemeHM.CYAN, 1.5, true)

	draw_string(police, Vector2(0.0, 12.0), "±%d µV · %d s" % [int(echelle_uv), int(DUREE_S)],
		HORIZONTAL_ALIGNMENT_RIGHT, size.x - 4.0, 11, ThemeHM.TEXTE_2)
