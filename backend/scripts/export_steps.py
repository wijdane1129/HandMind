"""S8 - Export the steps of the windows ("du signal au mouvement").

Replays one recording through the online classifier with keep_steps=True
and saves, for the chosen window(s), exactly the "etapes" message that the
bridge sends with --etapes. Two uses:

  1. Etudiant B builds the view in Godot from a real example, without
     running the whole chain (JSON file of one window, or JSONL of a run).
  2. The report: one figure that shows the 6 steps of the cahier
     (section 7) for one real window.

Usage (from backend/):
    python -m scripts.export_steps --subject 9                       # first well-classified movement window
    python -m scripts.export_steps --subject 9 --classe main_droite
    python -m scripts.export_steps --subject 9 --t 123.5             # window ending at 123.5 s
    python -m scripts.export_steps --subject 9 --tout                # every window -> data/etapes/S009.jsonl
    python -m scripts.export_steps --subject 9 --modele ..\\models\\calib_S009_riemann_B_3c.joblib

Outputs:
    docs/results/s8_etapes_S009.json         one "etapes" message
    docs/figures/s8_du_signal_au_mouvement.png
    data/etapes/S009.jsonl                   (--tout, one message per line, gitignored)
"""

import argparse
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from handmind import config  # noqa: E402
from handmind.online.classifier import OnlineClassifier  # noqa: E402
from handmind.online.sources import ReplaySource  # noqa: E402


def replay_steps(bundle, data, sfreq, ch_names, cues, **kwargs):
    """All (prediction message, etapes message) pairs of one recording."""
    clf = OnlineClassifier(bundle, ch_names, sfreq, keep_steps=True, **kwargs)
    src = ReplaySource(data, sfreq, ch_names, cues, speed=0)
    pairs = []
    for samples, ts, mk in src:
        for t, lab in mk:
            clf.push_marker(t, lab)
        msgs = clf.push(samples, ts)
        steps = {e["numero"]: e for e in clf.pop_steps()}
        pairs += [(m, steps[m["numero"]]) for m in msgs]
    return pairs


def pick(pairs, t=None, classe=None):
    """The window to show: the one ending closest to t, else the first window
    where the decision is a movement equal to the true class (a "good"
    example), optionally of a given class, else the first movement window."""
    if t is not None:
        return min(pairs, key=lambda p: abs(p[0]["t"] - t))
    want = [classe] if classe else [c for c in config.CLASSES if c != "repos"]
    for m, e in pairs:
        if m["classe"] in want and m["classe"] == m["vraie_classe"]:
            return m, e
    for m, e in pairs:
        if m["vraie_classe"] in want:
            return m, e
    return pairs[len(pairs) // 2]


def plot_steps(msg, e, path, title=""):
    """The 6 steps of section 7 on one figure."""
    fs = e["fs"]
    t = np.arange(len(e["brut"][0])) / fs
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(3, 2, height_ratios=[1, 1, 1])
    ax1 = fig.add_subplot(gs[0, :])
    ax2 = fig.add_subplot(gs[1, :], sharex=ax1)
    ax3 = fig.add_subplot(gs[2, 0])
    ax4 = fig.add_subplot(gs[2, 1])
    for i, c in enumerate(e["canaux"]):
        ax1.plot(t, e["brut"][i], lw=0.8, label=c)
        ax2.plot(t, e["filtre"][i], lw=0.8, label=c)
    ax1.set_title("1. Signal brut (dernière seconde, µV)", loc="left", fontsize=10)
    ax2.set_title("2-3. Filtré 8-30 Hz (filtre causal), fenêtre de 1 s", loc="left",
                  fontsize=10)
    ax2.set_xlabel("temps dans la fenêtre (s)")
    ax1.legend(loc="upper right", fontsize=8, ncol=3)
    bands = [k for k in e["puissance"][e["canaux"][0]] if not k.endswith("_pct")]
    x = np.arange(len(e["canaux"]))
    width = 0.8 / len(bands)
    for j, b in enumerate(bands):
        v = [e["puissance"][c][f"{b}_variation_pct"] for c in e["canaux"]]
        ax3.bar(x + j * width - 0.4 + width / 2, v, width, label=b)
    ax3.axhline(0, c="k", lw=0.8)
    ax3.set_xticks(x, e["canaux"])
    ax3.set_ylabel("variation vs référence (%)")
    ax3.set_title("4. Caractéristiques : puissance par bande\n"
                  "(négatif = désynchronisation)", loc="left", fontsize=10)
    ax3.legend(fontsize=8)
    names = list(e["probas"])
    vals = [e["probas"][n] for n in names]
    colors = ["tab:green" if n == e["classe_fenetre"] else "tab:grey" for n in names]
    ax4.barh(names, vals, color=colors)
    ax4.axvline(e["seuil"], ls="--", c="tab:red", label=f"seuil {e['seuil']}")
    ax4.set_xlim(0, 1)
    ax4.invert_yaxis()
    ax4.legend(fontsize=8, loc="lower right")
    ax4.set_title(f"5-6. Probabilités -> votes {e['votes']}\n"
                  f"décision : {e['classe']} (vraie : {msg['vraie_classe'] or '?'})",
                  loc="left", fontsize=10)
    fig.suptitle(title or "Du signal au mouvement")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def load_recording(subject):
    from handmind.data import load_physionet_raw
    raw = load_physionet_raw(subject)
    eeg = raw.copy().pick("eeg")
    cues = [(a["onset"] - raw.first_time, a["description"])
            for a in raw.annotations if a["description"] in config.EVENT_ID]
    return eeg.get_data(), raw.info["sfreq"], eeg.ch_names, cues


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", type=int, required=True)
    p.add_argument("--modele", default=None)
    p.add_argument("--t", type=float, default=None)
    p.add_argument("--classe", default=None, choices=config.CLASSES)
    p.add_argument("--tout", action="store_true", help="every window, JSONL")
    args = p.parse_args()

    from scripts.train import online_model_path
    path = Path(args.modele) if args.modele else online_model_path()
    bundle = joblib.load(path)
    data, sfreq, ch, cues = load_recording(args.subject)
    print(f"Replaying S{args.subject:03d} with {path.name} ...")
    pairs = replay_steps(bundle, data, sfreq, ch, cues)
    msg, e = pick(pairs, args.t, args.classe)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out = config.RESULTS_DIR / f"s8_etapes_S{args.subject:03d}.json"
    out.write_text(json.dumps({"prediction": msg, "etapes": e}, ensure_ascii=False,
                              indent=1), encoding="utf-8")
    fig = config.FIGURES_DIR / "s8_du_signal_au_mouvement.png"
    plot_steps(msg, e, fig, f"Du signal au mouvement - S{args.subject:03d}, "
               f"t = {msg['t']:.2f} s, modèle {bundle['model_name']} {bundle['config']}")
    print(f"window t={msg['t']} true={msg['vraie_classe']} decision={msg['classe']}")
    print(f"-> {out}\n-> {fig}")
    if args.tout:
        folder = config.DATA_DIR / "etapes"
        folder.mkdir(parents=True, exist_ok=True)
        jl = folder / f"S{args.subject:03d}.jsonl"
        with open(jl, "w", encoding="utf-8") as f:
            for m, st in pairs:
                f.write(json.dumps(st, ensure_ascii=False) + "\n")
                f.write(json.dumps(m, ensure_ascii=False) + "\n")
        print(f"-> {jl} ({len(pairs)} windows, etapes + prediction per window)")


if __name__ == "__main__":
    main()
