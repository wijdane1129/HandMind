"""
HandMind - Pilote du lecteur de dataset (Étudiant B).

Le pont WebSocket reçoit les commandes de l'interface Godot (play, pause, stop,
restart, set_speed, load : protocole v1.3). Ce module les transforme en actions
sur le lecteur : il lance backend/reader/lecteur.py en sous-processus et lui envoie
des ordres sur son entrée standard (pause, play, speed N, stop).

Usage dans le pont :
    pilote = Pilote(sujet=42, runs=[4, 8, 12])
    await pilote.appliquer({"cmd": "play"})
"""
import asyncio
import subprocess
import sys
from pathlib import Path

RUNS_VALIDES = (4, 6, 8, 10, 12, 14)
DUREE_RUN_S = 125.0   # une run PhysioNet dure environ 2 minutes
LECTEUR_PAR_DEFAUT = Path(__file__).resolve().parents[2] / "reader" / "lecteur.py"


class Pilote:
    """Lance, pilote et arrête lecteur.py."""

    def __init__(self, sujet=42, runs=(4, 8, 12), vitesse=1.0,
                 chemin=None, synthetique=False):
        self.chemin = Path(chemin) if chemin else LECTEUR_PAR_DEFAUT
        self.sujet = int(sujet)
        self.runs = [int(r) for r in runs]
        self.vitesse = float(vitesse)
        self.synthetique = synthetique
        self.pause = False
        self.proc = None

    # ---------- état ----------
    @property
    def actif(self):
        return self.proc is not None and self.proc.poll() is None

    def duree(self):
        """Durée d'un passage complet du lecteur, en secondes."""
        return DUREE_RUN_S * max(1, len(self.runs))

    # ---------- actions sur le sous-processus ----------
    def envoyer(self, ligne):
        """Envoie un ordre au lecteur (une ligne de texte). Sans effet s'il est arrêté."""
        if not self.actif:
            return
        try:
            self.proc.stdin.write(ligne + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            pass

    async def lancer(self):
        """(Re)lance le lecteur avec le sujet et les runs courants."""
        await self.arreter()
        cmd = [sys.executable, str(self.chemin),
               "--sujet", str(self.sujet),
               "--runs", *[str(r) for r in self.runs],
               "--vitesse", str(self.vitesse),
               "--boucle", "--attendre", "--commandes"]
        if self.synthetique:
            cmd.append("--synthetique")
        print("Lancement du lecteur :", " ".join(cmd), flush=True)
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, text=True)
        self.pause = False

    async def arreter(self, attente_s=5.0):
        """Arrête le lecteur proprement (il envoie le marqueur FIN), sinon le tue."""
        if not self.actif:
            self.proc = None
            self.pause = False
            return
        self.envoyer("stop")
        try:
            await asyncio.to_thread(self.proc.wait, attente_s)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.proc = None
        self.pause = False

    def tuer(self):
        """Arrêt immédiat, à appeler quand le pont se ferme."""
        if self.actif:
            self.proc.terminate()

    # ---------- commandes de l'interface ----------
    async def appliquer(self, cmd):
        """Exécute une commande du protocole v1.3."""
        nom = str(cmd.get("cmd", ""))
        print("Commande reçue :", cmd, flush=True)

        if nom == "pause":
            if self.actif:
                self.envoyer("pause")
                self.pause = True
        elif nom == "play":
            if self.actif:
                self.envoyer("play")
                self.pause = False
            else:
                await self.lancer()
        elif nom == "stop":
            await self.arreter()
        elif nom == "restart":
            await self.lancer()
        elif nom == "set_speed":
            try:
                v = float(cmd.get("value", 1))
            except (TypeError, ValueError):
                return
            self.vitesse = min(max(v, 1.0), 10.0)
            self.envoyer(f"speed {self.vitesse}")
        elif nom == "load":
            try:
                sujet = int(cmd["sujet"])
                runs = [int(r) for r in cmd["runs"]]
            except (KeyError, TypeError, ValueError):
                print("  load ignoré : sujet ou runs invalides", flush=True)
                return
            if not 1 <= sujet <= 109 or not runs or any(r not in RUNS_VALIDES for r in runs):
                print("  load ignoré : sujet ou runs hors limites", flush=True)
                return
            self.sujet, self.runs = sujet, runs
            await self.lancer()
        else:
            print("  commande inconnue, ignorée", flush=True)