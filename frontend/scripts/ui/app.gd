extends Control
# Interface HandMind (Étape 4) : squelette en 3 colonnes + avatar dans un SubViewport.
# Tout est construit par code. Les données viennent de l'Autoload Bus.

const ThemeHM := preload("res://scripts/ui/theme_handmind.gd")
const EegPlot := preload("res://scripts/ui/eeg_plot.gd")
const ProbaBars := preload("res://scripts/ui/proba_bars.gd")
const HistoryStrip := preload("res://scripts/ui/history_strip.gd")

# Sujets de démonstration (data/splits.json, clé "demo") : jamais vus à l'entraînement
const SUJETS_DEMO := [9, 10, 21, 44, 65, 72, 76, 87, 103, 106]
# [libellé, runs à jouer]. R04/R08/R12 = main gauche / main droite / repos
const CHOIX_RUNS := [["R04 + R08 + R12", [4, 8, 12]], ["R04", [4]], ["R08", [8]], ["R12", [12]],
	["R08 + R12 (calibrated on R04)", [8, 12]]]

# Cadrage de la caméra du panneau avatar (à ajuster selon ton avatar)
const CAM_POS := Vector3(0.0, 1.2, 3.6)
const CAM_CIBLE := Vector3(0.0, 1.1, 0.0)
const CAM_FOV := 40.0   # petit FOV = avatar plus gros, moins de déformation

const NOMS := {
	"repos": "Rest",
	"main_gauche": "Left Hand",
	"main_droite": "Right Hand",
	"deux_mains": "Both Hands",
	"deux_pieds": "Both Feet (Squat)",
}

var zone: VBoxContainer
var vues := {}

var label_classe: Label
var badge_resultat: Label
var label_verite: Label
var label_conf: Label
var label_mouvement: Label

var point_connexion: Label
var label_connexion: Label
var label_flux: Label
var label_latence: Label
var label_fps: Label
var label_temps: Label
var eeg_plot: Control
var barres: VBoxContainer
var historique: Control
var label_prec_gliss: Label
var label_prec_totale: Label

# Étape 10 : contrôles de lecture
var opt_sujet: OptionButton
var opt_run: OptionButton
var btn_charger: Button
var btn_play: Button
var btn_pause: Button
var btn_stop: Button
var btn_restart: Button
var btn_x1: Button
var btn_x5: Button
var barre_lecture: ProgressBar
var label_canaux: Label
var decisions_par_fenetre := 4  # une décision toutes les 250 ms
var vraie_precedente := ""
var depuis_changement := 0      # décisions reçues depuis le dernier changement de vraie classe
var label_classifieur: Label
var label_seuil: Label
var label_lecture: Label
var label_aide: Label
var controles: Array = []       # tous les widgets de contrôle
var controles_ok := false       # vrai seulement si le backend gère les commandes


func _ready() -> void:
	theme = ThemeHM.creer()
	set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	# Le rendu 3D se fait dans le SubViewport du panneau avatar, pas dans la fenêtre
	get_viewport().disable_3d = true
	_construire()

	Bus.eeg_recu.connect(eeg_plot.pousser)
	Bus.etapes_recues.connect(_on_etapes)
	Bus.prediction_recue.connect(_on_prediction)
	Bus.connexion_changee.connect(_on_connexion)
	Bus.etat_recu.connect(_on_etat)
	_on_connexion(false)

	var timer := Timer.new()
	timer.wait_time = 1.0
	timer.autostart = true
	timer.timeout.connect(_maj_fps)
	add_child(timer)


# ---------- Petits utilitaires ----------
func _label(texte: String, variation: String = "") -> Label:
	var l := Label.new()
	l.text = texte
	if variation != "":
		l.theme_type_variation = variation
	return l


func _etendre(c: Control, ratio: float = 1.0) -> Control:
	c.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	c.size_flags_vertical = Control.SIZE_EXPAND_FILL
	c.size_flags_stretch_ratio = ratio
	return c


func _espaceur() -> Control:
	var c := Control.new()
	c.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	return c


func _espaceur_v() -> Control:
	var c := Control.new()
	c.size_flags_vertical = Control.SIZE_EXPAND_FILL
	return c


# Panneau avec un titre ; le contenu s'ajoute avec _contenu(panneau)
func _panneau(titre: String) -> PanelContainer:
	var p := PanelContainer.new()
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 10)
	p.add_child(v)
	v.add_child(_label(titre, "Section"))
	return p


func _contenu(p: PanelContainer) -> VBoxContainer:
	return p.get_child(0) as VBoxContainer


func _ajouter_vue(cle: String, v: Control) -> void:
	vues[cle] = v
	_etendre(v)
	v.visible = (cle == "simulation")
	zone.add_child(v)


func _placeholder(titre: String, texte: String) -> PanelContainer:
	var p := _panneau(titre)
	_contenu(p).add_child(_label(texte, "Secondaire"))
	return p


# ---------- Construction ----------
func _construire() -> void:
	var fond := ColorRect.new()
	fond.color = ThemeHM.FOND
	fond.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	fond.mouse_filter = Control.MOUSE_FILTER_IGNORE
	add_child(fond)

	var marge := MarginContainer.new()
	marge.set_anchors_and_offsets_preset(Control.PRESET_FULL_RECT)
	for cote in ["left", "right", "top", "bottom"]:
		marge.add_theme_constant_override("margin_" + cote, 12)
	add_child(marge)

	var colonne := VBoxContainer.new()
	colonne.add_theme_constant_override("separation", 10)
	marge.add_child(colonne)

	colonne.add_child(_barre_haut())

	zone = VBoxContainer.new()
	_etendre(zone)
	colonne.add_child(zone)

	var simulation := HBoxContainer.new()
	simulation.add_theme_constant_override("separation", 10)
	simulation.add_child(_colonne_gauche())
	simulation.add_child(_colonne_centre())
	simulation.add_child(_colonne_droite())
	_ajouter_vue("simulation", simulation)
	_ajouter_vue("pipeline", _placeholder("Signal pipeline",
		"Vue « du signal au mouvement » : Étape 11 (semaine 8)."))
	_ajouter_vue("evaluation", _placeholder("Evaluation",
		"Matrice de confusion et résultats par configuration : Étape 11."))

	colonne.add_child(_barre_lecture())
	colonne.add_child(_barre_etat())


func _barre_haut() -> Control:
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 10)
	h.add_child(_label("HANDMIND", "Section"))
	h.add_child(_label("   "))

	var groupe := ButtonGroup.new()
	var titres := {"simulation": "Simulation", "pipeline": "Signal pipeline", "evaluation": "Evaluation"}
	for cle in titres:
		var b := Button.new()
		b.text = titres[cle]
		b.toggle_mode = true
		b.button_group = groupe
		b.button_pressed = (cle == "simulation")
		b.pressed.connect(_afficher_vue.bind(cle))
		h.add_child(b)

	h.add_child(_label("   Session 001 / Motor imagery", "Secondaire"))
	h.add_child(_espaceur())

	var badge := PanelContainer.new()
	badge.add_theme_stylebox_override("panel",
		ThemeHM.boite(Color(0.0, 0.83, 1.0, 0.12), ThemeHM.CYAN, 6, 10, 4))
	var txt := _label("DATASET REPLAY", "Secondaire")
	txt.add_theme_color_override("font_color", ThemeHM.CYAN)
	badge.add_child(txt)
	h.add_child(badge)

	var export := Button.new()
	export.text = "Export session"
	export.disabled = true   # Étape 12
	h.add_child(export)
	return h


func _afficher_vue(cle: String) -> void:
	for k in vues:
		vues[k].visible = (k == cle)


func _colonne_gauche() -> Control:
	var p := _panneau("Session setup")
	p.custom_minimum_size = Vector2(280, 0)
	var v := _contenu(p)

	v.add_child(_label("DATA SOURCE", "Secondaire"))
	v.add_child(_label("PhysioNet EEGMMIDB"))

	v.add_child(_label("SUBJECT (demo subjects)", "Secondaire"))
	opt_sujet = OptionButton.new()
	opt_sujet.add_item("—", 0)            # id 0 = aucun sujet choisi
	for s in SUJETS_DEMO:
		opt_sujet.add_item("S%03d" % s, s)   # id = numéro du sujet
	v.add_child(opt_sujet)

	v.add_child(_label("RUN", "Secondaire"))
	opt_run = OptionButton.new()
	for i in CHOIX_RUNS.size():
		opt_run.add_item(CHOIX_RUNS[i][0], i)
	v.add_child(opt_run)

	btn_charger = Button.new()
	btn_charger.text = "Load & play"
	btn_charger.pressed.connect(_on_charger)
	v.add_child(btn_charger)
	label_lecture = _label("", "Secondaire")
	v.add_child(label_lecture)

	v.add_child(_label("CHANNELS", "Secondaire"))
	label_canaux = _label("—")
	v.add_child(label_canaux)
	v.add_child(_label("CLASSIFIER", "Secondaire"))
	label_classifieur = _label("—")
	v.add_child(label_classifieur)
	v.add_child(_label("CONFIDENCE THRESHOLD", "Secondaire"))
	label_seuil = _label("—")
	v.add_child(label_seuil)

	v.add_child(_espaceur_v())
	v.add_child(_label("Dataset-only simulation\nNo physical EEG headset connected.", "Secondaire"))
	controles.append_array([opt_sujet, opt_run, btn_charger])
	return _etendre(p, 0.22)


func _colonne_centre() -> Control:
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 10)
	v.add_child(_etendre(_panneau_avatar()))
	v.add_child(_panneau_eeg())
	return _etendre(v, 0.5)


func _panneau_eeg() -> PanelContainer:
	var p := _panneau("EEG signal monitor")
	p.custom_minimum_size = Vector2(0, 210)
	eeg_plot = EegPlot.new()
	eeg_plot.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	eeg_plot.size_flags_vertical = Control.SIZE_EXPAND_FILL
	_contenu(p).add_child(eeg_plot)
	return p


func _panneau_avatar() -> PanelContainer:
	var p := _panneau("Avatar response")
	var v := _contenu(p)

	# Le SubViewport partage le monde 3D de la scène principale :
	# l'avatar et ses animations restent exactement où ils sont dans Main.tscn.
	var cadre := PanelContainer.new()
	cadre.add_theme_stylebox_override("panel",
		ThemeHM.boite(Color("0b1524"), ThemeHM.BORDURE, 10, 0, 0))
	_etendre(cadre)
	v.add_child(cadre)

	var conteneur := SubViewportContainer.new()
	conteneur.stretch = true
	_etendre(conteneur)
	cadre.add_child(conteneur)

	var sub := SubViewport.new()
	sub.transparent_bg = true
	conteneur.add_child(sub)

	var cam := Camera3D.new()
	sub.add_child(cam)
	cam.transform = Transform3D(Basis.looking_at(CAM_CIBLE - CAM_POS, Vector3.UP), CAM_POS)
	cam.fov = CAM_FOV
	cam.current = true

	var bas := HBoxContainer.new()
	bas.add_child(_label("CURRENT MOVEMENT", "Secondaire"))
	bas.add_child(_espaceur())
	label_mouvement = _label("Rest", "Section")
	bas.add_child(label_mouvement)
	v.add_child(bas)
	return p


func _colonne_droite() -> Control:
	var v := VBoxContainer.new()
	v.add_theme_constant_override("separation", 10)

	var p := _panneau("Movement classification")
	p.custom_minimum_size = Vector2(320, 0)
	var c := _contenu(p)
	c.add_child(_label("PREDICTED CLASS", "Secondaire"))
	var ligne := HBoxContainer.new()
	label_classe = _label("—", "TitreGrand")
	label_classe.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	badge_resultat = _label("")
	ligne.add_child(label_classe)
	ligne.add_child(badge_resultat)
	c.add_child(ligne)
	label_verite = _label("Dataset ground truth : —", "Secondaire")
	label_conf = _label("Confidence : —", "Secondaire")
	c.add_child(label_verite)
	c.add_child(label_conf)
	c.add_child(_label("CLASS PROBABILITIES", "Secondaire"))
	barres = ProbaBars.new()
	c.add_child(barres)
	v.add_child(p)

	v.add_child(_etendre(_panneau_historique()))
	return _etendre(v, 0.28)


func _barre_lecture() -> Control:
	var p := PanelContainer.new()
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 8)
	p.add_child(h)

	btn_play = _bouton("Play", {"cmd": "play"})
	btn_pause = _bouton("Pause", {"cmd": "pause"})
	btn_stop = _bouton("Stop", {"cmd": "stop"})
	btn_restart = _bouton("Restart", {"cmd": "restart"})
	for b in [btn_play, btn_pause, btn_stop, btn_restart]:
		h.add_child(b)

	var groupe := ButtonGroup.new()
	btn_x1 = _bouton_vitesse("x1", 1, groupe)
	btn_x5 = _bouton_vitesse("x5", 5, groupe)
	btn_x1.button_pressed = true
	h.add_child(btn_x1)
	h.add_child(btn_x5)

	label_temps = _label("00:00.00 / 00:00.00", "Section")
	h.add_child(label_temps)
	barre_lecture = ProgressBar.new()
	barre_lecture.show_percentage = false
	barre_lecture.custom_minimum_size = Vector2(0, 8)
	barre_lecture.size_flags_horizontal = Control.SIZE_EXPAND_FILL
	barre_lecture.size_flags_vertical = Control.SIZE_SHRINK_CENTER
	h.add_child(barre_lecture)
	label_aide = _label("Playback controls: waiting for backend support (protocol v1.3)", "Secondaire")
	h.add_child(label_aide)
	return p


func _barre_etat() -> Control:
	var h := HBoxContainer.new()
	h.add_theme_constant_override("separation", 18)
	point_connexion = _label("●")
	label_connexion = _label("", "Secondaire")
	label_flux = _label("Replay stream : waiting", "Secondaire")
	label_latence = _label("Latency : —", "Secondaire")
	label_fps = _label("Godot 4", "Secondaire")
	h.add_child(point_connexion)
	h.add_child(label_connexion)
	h.add_child(label_flux)
	h.add_child(label_latence)
	h.add_child(_espaceur())
	h.add_child(label_fps)
	return h


# ---------- Réaction aux données du Bus ----------
func _on_prediction(d: Dictionary) -> void:
	var classe: String = d["classe"]
	var vraie: String = d["vraie_classe"]
	var nom := str(NOMS.get(classe, classe))
	label_classe.text = nom
	label_mouvement.text = nom
	label_verite.text = "Dataset ground truth : " + str(NOMS.get(vraie, "—"))
	label_conf.text = "Confidence : %d %%" % int(d["confiance"] * 100.0)
	# Comme T15 : juste après un changement, la fenêtre mélange deux mouvements
	# et n'a pas de vraie classe unique. Pas de vert/rouge dans ce cas.
	depuis_changement = depuis_changement + 1 if vraie == vraie_precedente else 0
	vraie_precedente = vraie
	var connue := vraie != "" and depuis_changement >= decisions_par_fenetre
	var juste := connue and (classe == vraie)

	# Latence bout en bout : heure actuelle - heure Unix de la fenêtre (comme T13)
	var t: float = d["t"]
	if t > 1.0e9:
		var lat_ms: float = (Time.get_unix_time_from_system() - t) * 1000.0
		label_latence.text = "Latency : %d ms" % int(lat_ms)
	elif d["latence_ms"] >= 0.0:
		label_latence.text = "Latency : %d ms" % int(d["latence_ms"])
	if connue:
		badge_resultat.text = "✓ Correct" if juste else "✗ Error"
		badge_resultat.add_theme_color_override("font_color",
			ThemeHM.VERT if juste else ThemeHM.ROUGE)
	else:
		badge_resultat.text = ""
	historique.ajouter(-1 if not connue else (1 if juste else 0))
	_maj_precision()
	if not d["probas"].is_empty():
		barres.maj(d["probas"])


func _on_connexion(ok: bool) -> void:
	point_connexion.add_theme_color_override("font_color", ThemeHM.VERT if ok else ThemeHM.ROUGE)
	if Bus.SIMULATION:
		label_connexion.text = "Simulated source"
	else:
		label_connexion.text = "Python backend connected" if ok else "Python backend disconnected"
	if not ok:
		label_flux.text = "Replay stream : waiting"
		_activer_controles(false)


func _on_etat(d: Dictionary) -> void:
	var en_pause := bool(d.get("pause", false))
	if d.has("flux"):
		var ok := bool(d["flux"])
		if en_pause:
			label_flux.text = "Replay stream paused"
		else:
			label_flux.text = "Replay stream stable" if ok else "Replay stream lost"
		label_flux.add_theme_color_override("font_color", ThemeHM.TEXTE_2 if (ok or en_pause) else ThemeHM.ORANGE)
	if d.has("t_lecture") and d.has("duree"):
		var t := float(d["t_lecture"])
		var duree := float(d["duree"])
		label_temps.text = "%s / %s" % [_fmt(t), _fmt(duree)]
		barre_lecture.value = (t / duree * 100.0) if duree > 0.0 else 0.0
	if d.has("classifieur"):
		label_classifieur.text = str(d["classifieur"]) + ((" · config " + str(d["config"])) if d.has("config") else "")
	if d.has("fenetre_s"):
		decisions_par_fenetre = int(ceil(float(d["fenetre_s"]) / 0.25))
	if d.has("config"):
		label_canaux.text = {"A": "64 ch · Full cap", "B": "17 ch · Motor cortex", "C": "3 ch · C3 Cz C4"}.get(str(d["config"]), "—")
	if d.has("seuil"):
		label_seuil.text = "%d %%" % int(round(float(d["seuil"]) * 100.0))
	if d.has("sujet"):
		var idx := opt_sujet.get_item_index(int(str(d["sujet"]).trim_prefix("S")))
		if idx >= 0:
			opt_sujet.select(idx)

	# Les contrôles ne s'activent que si le backend dit qu'il les gère (champ "pause")
	if d.has("pause"):
		if not controles_ok:
			_activer_controles(true)
		var arrete := str(d.get("lecteur", "")) == "arret"
		btn_play.disabled = not (en_pause or arrete)   # arrêté : Play lance le lecteur
		btn_pause.disabled = en_pause or arrete
		var vitesse := int(d.get("vitesse", 1))
		btn_x1.set_pressed_no_signal(vitesse == 1)
		btn_x5.set_pressed_no_signal(vitesse == 5)
		var run_txt := (" · R%02d" % int(d["run"])) if d.has("run") else ""
		label_lecture.text = ("Stopped" if arrete else "Paused" if en_pause else "Playing") + run_txt + " · x%d" % vitesse


func _fmt(s: float) -> String:
	return "%02d:%05.2f" % [int(s / 60.0), fmod(s, 60.0)]


func _maj_fps() -> void:
	label_fps.text = "Godot 4 · %d FPS" % Engine.get_frames_per_second()


# ---------- Étape 8 : probabilités, historique, précision ----------
func _panneau_historique() -> PanelContainer:
	var p := _panneau("Prediction history")
	var c := _contenu(p)
	label_prec_gliss = _label("Last 60 decisions : —", "Secondaire")
	label_prec_totale = _label("Session accuracy : —", "Secondaire")
	c.add_child(label_prec_gliss)
	c.add_child(label_prec_totale)
	historique = HistoryStrip.new()
	_etendre(historique)
	c.add_child(historique)
	c.add_child(_label("green = correct · red = error · grey = transition / unknown", "Secondaire"))
	return p


# Le message "etapes" arrive juste avant la prédiction de même numéro
func _on_etapes(d: Dictionary) -> void:
	if d.has("probas"):
		barres.maj(d["probas"])


func _maj_precision() -> void:
	var g: float = historique.precision_glissante(60)
	var t: float = historique.precision_totale()
	label_prec_gliss.text = "Last 60 decisions : " + ("—" if g < 0.0 else "%d %%" % int(round(g * 100.0)))
	label_prec_totale.text = "Session accuracy : " + ("—" if t < 0.0 else "%d %% (%d decisions)" % [int(round(t * 100.0)), historique.n_connues])


# ---------- Étape 10 : contrôles de lecture ----------
func _bouton(texte: String, commande: Dictionary) -> Button:
	var b := Button.new()
	b.text = texte
	b.pressed.connect(func(): Bus.envoyer(commande))
	controles.append(b)
	return b


func _bouton_vitesse(texte: String, valeur: int, groupe: ButtonGroup) -> Button:
	var b := Button.new()
	b.text = texte
	b.toggle_mode = true
	b.button_group = groupe
	b.pressed.connect(func(): Bus.envoyer({"cmd": "set_speed", "value": valeur}))
	controles.append(b)
	return b


func _on_charger() -> void:
	var sujet := opt_sujet.get_selected_id()
	if sujet <= 0:
		return   # aucun sujet choisi
	var runs: Array = CHOIX_RUNS[opt_run.get_selected_id()][1]
	Bus.envoyer({"cmd": "load", "sujet": sujet, "runs": runs})


func _activer_controles(ok: bool) -> void:
	controles_ok = ok
	for c in controles:
		c.disabled = not ok
		c.tooltip_text = "" if ok else "Needs backend support for playback commands (protocol v1.3)"
	label_aide.visible = not ok
	if not ok:
		label_lecture.text = ""
