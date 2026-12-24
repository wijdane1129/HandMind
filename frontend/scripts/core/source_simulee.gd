extends Node
# Fausse source de données : imite le backend de l'Étudiant A (protocole v2 + commandes v1.3).
# Active seulement si Bus.SIMULATION = true. Permet de développer l'interface
# sans lecteur, sans pont et sans modèle. Elle obéit aux commandes de l'interface
# (play, pause, stop, restart, set_speed, load) comme le fera le vrai backend.

const CLASSES := ["repos", "main_gauche", "main_droite", "deux_mains", "deux_pieds"]
const PAS_PREDICTION := 0.25   # une prédiction toutes les 250 ms
const PAS_EEG := 0.05          # un paquet EEG toutes les 50 ms (8 échantillons)
const PAS_ETAT := 0.5
const PAS_STATS := 2.0
const PROBA_ERREUR := 0.25     # part de prédictions fausses simulées
const DUREE_RUN := 125.0       # une run PhysioNet dure environ 2 minutes

var numero := 0
var vraie := "repos"
var t_lecture := 0.0
var correctes := 0
var total := 0
var phase_eeg := 0.0
var acc_pred := 0.0
var acc_eeg := 0.0
var acc_etat := 0.0
var acc_stats := 0.0

# état de la lecture (modifié par les commandes de l'interface)
var en_pause := false
var arret := false
var vitesse := 1
var sujet := 72
var runs: Array = [4, 8, 12]


func _ready() -> void:
	if not Bus.SIMULATION:
		set_process(false)
		return
	Bus.commande.connect(_on_commande)
	# on attend une image pour que l'interface ait eu le temps de se connecter au Bus
	await get_tree().process_frame
	Bus.connexion_changee.emit(true)


func duree() -> float:
	return DUREE_RUN * maxf(1.0, float(runs.size()))


func _process(delta: float) -> void:
	acc_etat += delta
	if acc_etat >= PAS_ETAT:
		acc_etat -= PAS_ETAT
		_emettre_etat()
	if en_pause or arret:
		return

	# à la vitesse x5, le temps de lecture avance 5 fois plus vite
	var d := delta * vitesse
	t_lecture = fmod(t_lecture + d, duree())
	acc_pred += d
	acc_eeg += d
	acc_stats += delta

	while acc_pred >= PAS_PREDICTION:
		acc_pred -= PAS_PREDICTION
		_emettre_prediction()
	while acc_eeg >= PAS_EEG:
		acc_eeg -= PAS_EEG
		_emettre_eeg()
	if acc_stats >= PAS_STATS:
		acc_stats -= PAS_STATS
		_emettre_stats()


# ---------- Commandes de l'interface ----------
func _on_commande(d: Dictionary) -> void:
	match str(d.get("cmd", "")):
		"play":
			if arret:
				_remettre_a_zero()
			arret = false
			en_pause = false
		"pause":
			en_pause = true
		"stop":
			arret = true
			en_pause = true
			t_lecture = 0.0
		"restart":
			_remettre_a_zero()
			arret = false
			en_pause = false
		"set_speed":
			vitesse = clampi(int(d.get("value", 1)), 1, 10)
		"load":
			sujet = int(d.get("sujet", sujet))
			runs = d.get("runs", runs)
			_remettre_a_zero()
			arret = false
			en_pause = false
	_emettre_etat()


func _remettre_a_zero() -> void:
	t_lecture = 0.0
	numero = 0
	correctes = 0
	total = 0
	acc_pred = 0.0
	acc_eeg = 0.0
	acc_stats = 0.0


# ---------- Messages émis ----------
func _emettre_prediction() -> void:
	# la vraie classe change toutes les 12 prédictions (3 s)
	if numero % 12 == 0:
		vraie = CLASSES[int(numero / 12.0) % CLASSES.size()]

	var predite: String = vraie
	if randf() < PROBA_ERREUR:
		predite = CLASSES[randi() % CLASSES.size()]

	# probabilités : la classe prédite domine, somme = 1
	var brut := {}
	var somme := 0.0
	for c in CLASSES:
		var v: float = randf() * 0.3
		if c == predite:
			v += 0.6
		brut[c] = v
		somme += v
	var probas := {}
	for c in CLASSES:
		probas[c] = snappedf(brut[c] / somme, 0.001)

	total += 1
	if predite == vraie:
		correctes += 1

	Bus.prediction_recue.emit({
		"numero": numero,
		"classe": predite,
		"confiance": probas[predite],
		"vraie_classe": vraie,
		"t": Time.get_unix_time_from_system(),
		"probas": probas,
		"latence_ms": randf_range(80.0, 160.0),
		"seuil_ok": probas[predite] >= 0.7,
		"fenetres_ok": 3 if probas[predite] >= 0.7 else 1,
	})
	numero += 1


func _emettre_eeg() -> void:
	var brut: Array = [[], [], []]
	var filtre: Array = [[], [], []]
	for i in 8:
		phase_eeg += 1.0 / 160.0
		for k in 3:
			var f: float = sin(TAU * 10.0 * phase_eeg + k) * 20.0 \
				+ sin(TAU * 22.0 * phase_eeg + 2.0 * k) * 8.0
			filtre[k].append(f)
			brut[k].append(f + sin(TAU * 0.3 * phase_eeg) * 40.0 + randf_range(-10.0, 10.0))
	Bus.eeg_recu.emit({
		"type": "eeg",
		"t": Time.get_unix_time_from_system(),
		"canaux": ["C3", "Cz", "C4"],
		"brut": brut,
		"filtre": filtre,
	})


func _emettre_etat() -> void:
	var idx := clampi(int(t_lecture / DUREE_RUN), 0, maxi(0, runs.size() - 1))
	Bus.etat_recu.emit({
		"type": "etat",
		"flux": not arret and not en_pause,
		"t": Time.get_unix_time_from_system(),
		"t_lecture": t_lecture,
		"duree": duree(),
		"sujet": sujet,
		"run": int(runs[idx]) if runs.size() > 0 else 0,
		"vitesse": vitesse,
		"pause": en_pause,
		"config": "B",
		"classifieur": "Riemann",
		"seuil": 0.4,
	})


func _emettre_stats() -> void:
	var precision: float = 0.0
	if total > 0:
		precision = float(correctes) / float(total)
	Bus.stats_recues.emit({
		"type": "stats",
		"precision": precision,
		"correctes": correctes,
		"total": total,
	})
