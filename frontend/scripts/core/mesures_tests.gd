extends Node
# Autoload "Mesures" : mesure les tests T13 (latence) et T14 (cohérence avatar)
# sur la nouvelle architecture. Il observe Bus.prediction_recue et ne modifie rien.
#
# Réglage : MODE = "T13", "T14" ou "" (désactivé).
# Résultats : user://resultats_T13.txt et user://resultats_T14.txt

const MODE := "T13"
const N_T13 := 200            # messages mesurés pour la latence (environ 50 s avec un pas de 250 ms)
const N_T14 := 100            # messages envoyés par ws_server.py --nombre 100
const SEUIL_MS := 500.0       # critère T13 : latence < 500 ms (hors durée de fenêtre)

# Classe du message -> animation attendue. À adapter aux noms de ton AnimationPlayer.
const ANIMATIONS := {
	"repos": "repos",
	"main_gauche": "main_gauche",
	"main_droite": "main_droite",
	"deux_mains": "deux_bras",
	"deux_pieds": "accroupi",
}

var latences: Array = []
var lignes: Array = []
var numeros: Array = []
var n_ok := 0
var n_erreurs := 0
var fini := false
var anim: AnimationPlayer


func _ready() -> void:
	if MODE == "":
		return
	Bus.prediction_recue.connect(_on_prediction)
	Bus.connexion_changee.connect(_on_connexion)
	print("Mesures : mode ", MODE)


# Nouvelle connexion = nouvelle mesure
func _on_connexion(ok: bool) -> void:
	if ok:
		_remettre_a_zero()


func _remettre_a_zero() -> void:
	latences.clear()
	lignes.clear()
	numeros.clear()
	n_ok = 0
	n_erreurs = 0
	fini = false


func _on_prediction(d: Dictionary) -> void:
	if fini:
		return
	# On attend une image : l'animation a eu le temps de démarrer
	await get_tree().process_frame
	if fini:
		return
	if MODE == "T13":
		_mesurer_t13(d)
	elif MODE == "T14":
		_verifier_t14(d)


# ---------- T13 : latence de bout en bout ----------
func _mesurer_t13(d: Dictionary) -> void:
	var t: float = d["t"]
	if t < 1.0e9:
		return   # t n'est pas une heure Unix : pas de mesure possible
	var lat_ms: float = (Time.get_unix_time_from_system() - t) * 1000.0
	latences.append(lat_ms)
	lignes.append("n°%d classe=%s latence=%.1f ms" % [d["numero"], d["classe"], lat_ms])
	if latences.size() >= N_T13:
		_ecrire_t13()


func _ecrire_t13() -> void:
	fini = true
	var tri: Array = latences.duplicate()
	tri.sort()
	var n: int = tri.size()
	var mediane: float = tri[int(n / 2.0)]
	var p95: float = tri[int(ceil(0.95 * n)) - 1]
	var maxi: float = tri[n - 1]
	var reussi: bool = p95 < SEUIL_MS
	var resume := "T13 : %d messages, latence médiane %.1f ms, 95e centile %.1f ms, max %.1f ms -> %s" % [
		n, mediane, p95, maxi, "RÉUSSI" if reussi else "ÉCHEC"]
	_ecrire("user://resultats_T13.txt", resume)


# ---------- T14 : cohérence avatar ----------
func _verifier_t14(d: Dictionary) -> void:
	if anim == null:
		anim = get_tree().root.find_child("AnimationPlayer", true, false) as AnimationPlayer
		if anim == null:
			push_warning("Mesures : AnimationPlayer introuvable")
			return
	var classe: String = d["classe"]
	var attendue: String = ANIMATIONS.get(classe, "")
	var jouee: String = anim.current_animation
	var bon: bool = (attendue != "" and jouee == attendue)
	numeros.append(int(d["numero"]))
	if bon:
		n_ok += 1
	else:
		n_erreurs += 1
	lignes.append("n°%d classe=%s anim_attendue=%s anim_jouee=%s %s" % [
		d["numero"], classe, attendue, jouee, "OK" if bon else "ERREUR"])
	if numeros.size() >= N_T14:
		_ecrire_t14()


func _ecrire_t14() -> void:
	fini = true
	var uniques := {}
	for n in numeros:
		uniques[n] = true
	var doublons: int = numeros.size() - uniques.size()
	var sequence_complete: bool = (numeros.min() == 0 and numeros.max() == N_T14 - 1)
	var reussi: bool = (numeros.size() == N_T14 and n_ok == N_T14 and n_erreurs == 0
		and doublons == 0 and sequence_complete)
	var resume := "T14 : %d reçus, %d animations correctes, %d erreurs, %d doublons -> %s" % [
		numeros.size(), n_ok, n_erreurs, doublons, "RÉUSSI" if reussi else "ÉCHEC"]
	_ecrire("user://resultats_T14.txt", resume)


# ---------- Écriture du fichier ----------
func _ecrire(chemin: String, resume: String) -> void:
	print(resume)
	var f := FileAccess.open(chemin, FileAccess.WRITE)
	if f == null:
		push_warning("Mesures : impossible d'écrire " + chemin)
		return
	f.store_line(resume)
	for ligne in lignes:
		f.store_line(ligne)
	f.close()
	print("Log écrit dans : ", ProjectSettings.globalize_path(chemin))
