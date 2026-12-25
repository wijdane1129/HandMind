"""
HandMind - Semaine 6/7 (Étudiant A, modifié par l'Étudiant B pour les commandes)
Pont RÉEL : flux LSL du lecteur -> classifieur en ligne -> WebSocket -> Godot.

C'est le pont_lsl.py de l'Étudiant B (S5) avec le vrai classifieur à la place
du classifieur factice. Même port, mêmes deux types de messages
(docs/protocole_json.md), donc rien à changer côté Godot :

  prédiction : {"numero", "classe", "confiance", "vraie_classe", "t"}
               une toutes les 250 ms (ou seulement aux changements, --envoi changement)
               t = heure Unix du DERNIER échantillon de la fenêtre classifiée
  état       : {"type": "etat", "flux": true/false, "t", ...} toutes les 0,5 s
               + t_lecture, duree, classifieur, config, seuil, nb_classes (v1.3)
               + lecteur, sujet, runs, vitesse, pause (avec --piloter-lecteur)
  étapes (S8, option --etapes) : {"type": "etapes", ...} une par décision,
               les étapes de la fenêtre pour la vue « du signal au mouvement »
               (docs/S8_ETAPES.md, proposition de protocole v1.3)

Commandes reçues de l'interface (protocole v1.3, JSON, une par message) :
  {"cmd": "play"} {"cmd": "pause"} {"cmd": "stop"} {"cmd": "restart"}
  {"cmd": "set_speed", "value": 1} {"cmd": "load", "sujet": 42, "runs": [4, 8, 12]}
Elles ne s'exécutent qu'avec --piloter-lecteur : le pont lance alors lui-même le
lecteur (reader/lecteur.py) et le pilote. Sans cette option, elles sont ignorées et
le lecteur se lance à la main comme avant.

Différences avec le classifieur factice :
- la prédiction ne part plus du marqueur : elle vient du signal EEG (fenêtre
  glissante de 2 s), le marqueur ne sert qu'à remplir "vraie_classe" ;
- le lecteur envoie des microvolts, le modèle attend des volts : conversion
  automatique à partir de desc/unit du flux ;
- "NOUVEAU_RUN" remet le filtre à zéro (le signal saute d'un run à l'autre),
  "FIN" termine la séance et affiche le bilan (précision en ligne, T12).

Lancement (3 terminaux, depuis backend/) :
    python reader/lecteur.py --sujet 42 --runs 4 8 12 --attendre
    python -m handmind.server.pont_classifieur
    (puis la scène Godot)

Lancement piloté par l'interface (2 terminaux) :
    python -m handmind.server.pont_classifieur --piloter-lecteur --etapes
    (puis la scène Godot : le bouton Play lance le lecteur)
"""
import argparse#écupérer les paramètres donnés au programme depuis le terminal.
import asyncio#gérer plusieurs opérations de manière asynchrone.
import csv
import json
import time
from collections import Counter#compter le nombre d'occurrences de chaque élément dans une séquence.
from pathlib import Path

import joblib#permet de sauvegarder et de recharger des objets Python. 
import numpy as np
import websockets

from handmind import config
from handmind.online.classifier import OnlineClassifier, bundle_threshold
from handmind.online.sources import LSLSource
from handmind.server.pilote_lecteur import Pilote

CLIENTS = set()
COMMANDES = asyncio.Queue()

# ce fichier sert à preparer et transmettre les messages json via websocket
async def handler(ws, *_):#gérer les connexions WebSocket
    CLIENTS.add(ws)
    print(f"Client connecté ({len(CLIENTS)} au total)")
    try:
        async for texte in ws:               # lit les messages envoyés par Godot
            try:
                cmd = json.loads(texte)
            except ValueError:
                continue
            if isinstance(cmd, dict) and "cmd" in cmd:
                COMMANDES.put_nowait(cmd)
    finally:
        CLIENTS.discard(ws)
        print(f"Client déconnecté ({len(CLIENTS)} restant)")


def envoyer(message):
    if CLIENTS:
        websockets.broadcast(CLIENTS, json.dumps(message, ensure_ascii=False))#dumps transforme un objet Python en chaîne JSON.


def chemin_modele(path=None):#retrouver le modèle entraîné
    from scripts.train import online_model_path
    p = Path(path) if path else online_model_path()
    if not p.exists():
        raise SystemExit(f"{p} introuvable : lancer d'abord "
                         "`python -m scripts.train --online`")
    return p


def modele_pour(bundle, pilote, args):
    """Le modèle calibré du sujet piloté, s'il existe et si le run de calibration
    n'est pas rejoué : sinon on noterait le modèle sur ce qu'il a déjà appris."""
    from scripts.calibrate_adaptive import calib_path
    if pilote is None or args.modele:
        return bundle
    path = calib_path(pilote.sujet)
    if not path.exists():
        return bundle
    calibre = joblib.load(path)
    if set(calibre["calib_runs"]) & set(pilote.runs):
        return bundle
    return calibre


class Seance:
    """Une connexion au lecteur : source LSL + classifieur + bilan."""

    def __init__(self, source, bundle, args):
        self.source = source
        self.clf = OnlineClassifier(bundle, source.ch_names, source.sfreq,
                                    threshold=args.threshold, n_vote=args.vote,
                                    scale=source.scale, to_t=source.to_unix,
                                    keep_steps=getattr(args, "etapes", False))
        self.args = args
        self.messages = []
        self.derniere_classe = None
        self.dernier_eeg = 0.0
        self.n_ech = 0                      # échantillons reçus (position de lecture)
        self.debut = time.time()
        self.fichier = None
        self.writer = None
        if args.log:
            self.fichier = open(args.log, "w", newline="", encoding="utf-8")
            self.writer = csv.writer(self.fichier)
            self.writer.writerow(["numero", "t", "classe", "confiance",
                                  "vraie_classe", "latence_ms"])

    def tour(self):#récupérer et traiter les données EEG
        """Une lecture non bloquante du flux. Renvoie les messages produits."""
        samples, ts, marqueurs = self.source.pull(timeout=0.0)
        for t, label in marqueurs:
            if str(label) not in config.EVENT_ID:
                print("Marqueur technique :", label)
            self.clf.push_marker(t, label)
        if not len(ts):
            return []
        self.n_ech += len(ts)
        self.dernier_eeg = time.time()
        sortie = []
        nouveaux = self.clf.push(samples, ts)
        etapes = {e["numero"]: e for e in self.clf.pop_steps()}
        for msg in nouveaux:
            e = etapes.get(msg["numero"])
            if e is not None and msg["numero"] % max(1, getattr(self.args, "etapes_tous", 1)) == 0:#getattr: permet de récupérer un attribut d'un objet.
                sortie.append(e)     # S8: the steps first, then the decision
            self.messages.append(msg)
            if self.writer:
                self.writer.writerow([msg["numero"], msg["t"], msg["classe"],
                                      msg["confiance"], msg["vraie_classe"],
                                      round(self.clf.latency_ms[-1], 2)])
            if self.args.envoi == "changement" and msg["classe"] == self.derniere_classe:
                continue
            self.derniere_classe = msg["classe"]
            sortie.append(msg)
        return sortie

    def terminee(self, attente_max, en_pause=False):#savoir si la séance est terminée
        """FIN reçu, lecteur arrêté (plus d'EEG), ou flux mort dès le départ
        (on a retrouvé le flux d'un lecteur en train de se fermer).
        Une pause demandée par l'interface n'est pas une fin de lecture."""
        maintenant = time.time()#récupère le timestamp actuel.
        if self.clf.ended:
            return True
        if en_pause:
            self.dernier_eeg = maintenant   # sinon la reprise passe pour un flux mort
            return False
        if self.dernier_eeg:
            return maintenant - self.dernier_eeg > attente_max
        return maintenant - self.debut > attente_max + 5.0

    def bilan(self):
        if self.fichier:
            self.fichier.close()
            self.fichier = None
        m = [x for x in self.messages if x["vraie_classe"]]
        if not self.messages:
            print("Aucune décision.")
            return
        lat = np.array(self.clf.latency_ms)
        print(f"\n--- Bilan : {len(self.messages)} décisions ---")
        if m:
            ok = np.mean([x["classe"] == x["vraie_classe"] for x in m])
            print(f"Décision = vraie classe : {ok:.1%}")
        print("Décisions par classe :", dict(Counter(x["classe"] for x in self.messages)))
        med, p95 = np.median(lat), np.percentile(lat, 95)
        verdict = "OK" if med < config.T12_MEDIAN_MS and p95 < config.T12_P95_MS else "ÉCHEC"
        print(f"T12 (chunk reçu -> décision) : médiane {med:.1f} ms, "
              f"95e centile {p95:.1f} ms -> {verdict}")


def message_etat(seance, bundle, args, pilote, maintenant):
    """Message d'état envoyé toutes les 0,5 s (flux, lecture, modèle, lecteur)."""
    en_pause = pilote is not None and pilote.pause and pilote.actif
    flux_ok = (seance is not None and seance.dernier_eeg > 0 and
               maintenant - seance.dernier_eeg < config.WS_STREAM_LOST_S)
    flux_ok = flux_ok or (seance is not None and en_pause)

    duree = pilote.duree() if pilote is not None else args.duree_lecture
    t_lecture = 0.0
    if seance is not None and seance.source.sfreq:
        t_lecture = seance.n_ech / seance.source.sfreq
        if duree > 0:
            t_lecture = t_lecture % duree

    etat = {
        "type": "etat", "flux": flux_ok, "t": round(maintenant, 4),
        "t_lecture": round(t_lecture, 2),
        "duree": duree,
        "classifieur": str(bundle["model_name"]),
        "config": str(bundle["config"]),
        "fenetre_s": bundle.get("window_s", config.ONLINE_WINDOW_S),
        "seuil": (bundle_threshold(bundle) if args.threshold is None
                  else args.threshold),
        "nb_classes": len(bundle["classes"]),
    }
    if pilote is not None:
        etat.update({
            "lecteur": "pause" if en_pause else ("lecture" if pilote.actif else "arret"),
            "sujet": pilote.sujet,
            "runs": pilote.runs,
            "vitesse": pilote.vitesse,
            "pause": en_pause,
        })
    return etat, flux_ok


async def boucle(bundle, args, pilote=None):
    seance = None
    general = bundle            # sans calibration
    prochain_etat = 0.0
    flux_precedent = None
    t_fin = time.time() + args.duree if args.duree else None

    while t_fin is None or time.time() < t_fin:
        # 0) commandes de l'interface (play, pause, stop, restart, set_speed, load)
        while not COMMANDES.empty():
            cmd = COMMANDES.get_nowait()
            if pilote is None:
                print("Commande ignorée (pont lancé sans --piloter-lecteur) :", cmd)
            else:
                await pilote.appliquer(cmd)

        # 1) connexion au lecteur (dans un thread : la recherche LSL bloque)
        if seance is None:
            try:
                source = await asyncio.to_thread(LSLSource, timeout=1.0)#asyncio.to_thread() exécute donc cette opération dans un thread séparé.
                bundle = modele_pour(general, pilote, args)
                seance = Seance(source, bundle, args)
                print("Lecteur trouvé, classifieur prêt "
                      f"(modèle {bundle['model_name']}, config {bundle['config']}, "
                      f"{len(bundle['classes'])} classes)")
            except RuntimeError:
                pass
            except ValueError as err:   # mauvais canaux / fréquence
                raise SystemExit(f"Flux incompatible avec le modèle : {err}")

        # 2) signal -> décisions -> Godot
        if seance is not None:
            for msg in seance.tour():
                envoyer(msg)
                if msg.get("type") == "etapes":
                    continue
                if not args.silencieux:
                    signe = "OK " if msg["classe"] == msg["vraie_classe"] else "FAUX"
                    print(f"[{signe}] n°{msg['numero']} prédite={msg['classe']} "
                          f"vraie={msg['vraie_classe'] or '?'} conf={msg['confiance']}")
            # fin de la lecture, ou lecteur arrêté : bilan puis attente d'un nouveau
            en_pause = pilote is not None and pilote.pause and pilote.actif
            if seance.terminee(args.attente_max, en_pause=en_pause):
                if seance.messages:
                    seance.bilan()
                seance = None
                if args.une_seance:
                    break
                # laisser le temps au lecteur qui se ferme de disparaître du
                # réseau LSL, sinon on se reconnecte à son flux mourant
                await asyncio.sleep(2.0)
                print("En attente d'un nouveau lecteur...")

        # 3) message d'état toutes les 0,5 s
        maintenant = time.time()
        if maintenant >= prochain_etat:
            prochain_etat = maintenant + config.WS_STATE_PERIOD_S
            etat, flux_ok = message_etat(seance, bundle, args, pilote, maintenant)
            envoyer(etat)
            if flux_ok != flux_precedent:
                print("Flux EEG :", "reçu" if flux_ok else "perdu")
                flux_precedent = flux_ok

        await asyncio.sleep(0.01)

    if seance is not None:
        seance.bilan()


def lire_arguments(argv=None):
    p = argparse.ArgumentParser(description="HandMind - pont réel (S6)")
    p.add_argument("--port", type=int, default=config.WS_PORT)
    p.add_argument("--modele", default=None,
                   help="fichier .joblib (défaut : modèle en ligne du choix S4)")
    p.add_argument("--threshold", type=float, default=None,
                   help="défaut : le seuil enregistré avec le modèle")
    p.add_argument("--vote", type=int, default=config.ONLINE_N_VOTE)
    p.add_argument("--envoi", choices=["tout", "changement"], default="tout",
                   help="tout = un message toutes les 250 ms ; changement = "
                        "seulement quand la décision change")
    p.add_argument("--log", default=None, help="CSV de toutes les décisions")
    p.add_argument("--duree", type=float, default=0.0,
                   help="arrêt après N secondes (0 = jamais)")
    p.add_argument("--attente-max", type=float, default=3.0,
                   help="secondes sans EEG avant de considérer le lecteur arrêté")
    p.add_argument("--une-seance", action="store_true",
                   help="s'arrêter à la fin de la première lecture")
    p.add_argument("--silencieux", action="store_true")
    p.add_argument("--etapes", action="store_true",
                   help="S8 : envoyer aussi les étapes de chaque fenêtre "
                        "(vue « du signal au mouvement »)")
    p.add_argument("--etapes-tous", type=int, default=config.STEPS_EVERY,
                   help="une étape toutes les N décisions (défaut 1 = toutes)")
    p.add_argument("--duree-lecture", type=float, default=375.0,
                   help="durée d'un passage du lecteur en secondes quand il est lancé "
                        "à la main (375 pour les runs 4 8 12, 750 pour les six runs)")
    p.add_argument("--piloter-lecteur", action="store_true",
                   help="lancer et piloter reader/lecteur.py depuis les commandes de "
                        "l'interface (play, pause, stop, restart, set_speed, load)")
    p.add_argument("--sujet", type=int, default=42,
                   help="sujet au premier Play avec --piloter-lecteur")
    p.add_argument("--runs", type=int, nargs="+", default=[4, 8, 12],
                   help="runs au premier Play avec --piloter-lecteur")
    p.add_argument("--synthetique", action="store_true",
                   help="lecteur en bruit synthétique (test sans téléchargement)")
    return p.parse_args(argv)


async def main(argv=None):
    args = lire_arguments(argv)
    path = chemin_modele(args.modele)
    bundle = joblib.load(path)
    pilote = None
    if args.piloter_lecteur:
        pilote = Pilote(sujet=args.sujet, runs=args.runs, synthetique=args.synthetique)
    try:
        async with websockets.serve(handler, config.WS_HOST, args.port):
            print(f"Pont réel sur ws://{config.WS_HOST}:{args.port} - modèle {path.name}")
            if pilote is not None:
                print("Lecteur piloté par l'interface : appuyer sur Play pour le lancer "
                      f"(sujet {pilote.sujet}, runs {pilote.runs}).")
            print(f"En attente des flux LSL {config.LSL_EEG_NAME} et {config.LSL_MARKER_NAME}...")
            await boucle(bundle, args, pilote)
    finally:
        if pilote is not None:
            pilote.tuer()


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        print("Pont arrêté")