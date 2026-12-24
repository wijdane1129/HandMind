"""S7 - Test T10: robustness (noise, eye blinks, lost electrode).

For each subject: 5-fold intra-subject CV, the model is trained on CLEAN
training trials, then the same test trials are scored clean and perturbed.
Loss = clean accuracy - perturbed accuracy. T10 passes if the mean loss is
<= 10 points for each nominal perturbation (white noise 5 dB, blinks
150 µV, loss of C3 / Cz / C4).

Usage (from backend/):
    python -m scripts.robustness                          # 95 train subjects, 2 classes, config B, riemann
    python -m scripts.robustness --classes 3
    python -m scripts.robustness --models riemann csp_lda --configs B C
    python -m scripts.robustness --subjects 1 2 3         # quick check

Outputs:
    docs/results/s7_t10.csv / .md
    docs/figures/s7_t10.png          accuracy loss per perturbation
    docs/figures/s7_t10_exemple.png  one trial: clean vs perturbed (C3)
"""

import argparse

import matplotlib
import mne
matplotlib.use("Agg")
mne.set_log_level("WARNING")   # CSP prints every covariance otherwise
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from handmind import config  # noqa: E402
from handmind.evaluation import balance_classes  # noqa: E402
from handmind.models import ALL_MODELS, MODELS, make_model  # noqa: E402
from handmind.preprocessing import load_epochs  # noqa: E402
from handmind.robustness import (add_blinks, add_noise, drop_channel,  # noqa: E402
                                 nominal_labels, robustness_subject,
                                 signal_power)
from scripts.evaluate import default_subjects, ensure_epochs  # noqa: E402


def run(datasets, models, cfg, balance):
    rows = []
    for d in datasets:
        X, y = (balance_classes(d["X"], d["y"]) if balance else (d["X"], d["y"]))
        for m in models:
            res = robustness_subject(make_model(m, X.shape[1]), X, y, d["ch_names"])
            clean = res["propre"][2]
            for label, (fam, lvl, acc) in res.items():
                rows.append({"subject": d["subject"], "model": m, "config": cfg,
                             "perturbation": label, "famille": fam, "niveau": lvl,
                             "acc": acc, "acc_propre": clean,
                             "perte": clean - acc})
            print(f"S{d['subject']:03d} {cfg} {m:9s} propre {clean:.3f}  " +
                  "  ".join(f"{k}: {v[2]:.3f}" for k, v in res.items() if k != "propre"))
    return rows


def summary(df):
    g = df.groupby(["model", "config", "perturbation"], sort=False)
    out = g.agg(acc=("acc", "mean"), acc_propre=("acc_propre", "mean"),
                perte=("perte", "mean"), perte_std=("perte", "std"),
                n=("subject", "nunique")).reset_index()
    out["nominal"] = out.apply(lambda r: r.perturbation in nominal_labels(
        config.CHANNEL_CONFIGS[r.config]), axis=1)
    out["t10_ok"] = out["perte"] <= config.T10_MAX_DROP
    return out


def to_markdown(s, n_classes):
    lines = ["# S7 - T10 : robustesse", "",
             f"{n_classes} classes, intra-sujet, {config.N_FOLDS} plis. Le modèle est "
             "entraîné sur les essais **propres**, puis les mêmes essais de test sont "
             "notés propres et perturbés. Perte = précision propre - précision perturbée.",
             f"Critère T10 : perte ≤ {100 * config.T10_MAX_DROP:.0f} points pour chaque "
             "perturbation nominale (marquée ★).", "",
             "Les artefacts sont ajoutés **avant** le filtre 8-30 Hz, comme dans un "
             "vrai enregistrement : un clignement est surtout sous 4 Hz, le filtre en "
             "enlève donc la plus grande partie.", ""]
    for (m, c), g in s.groupby(["model", "config"], sort=False):
        nom = g[g.nominal]
        verdict = "OK" if nom.t10_ok.all() else "ÉCHEC"
        lines += [f"## {m}, config {c} ({len(config.CHANNEL_CONFIGS[c])} canaux) "
                  f"— T10 : {verdict}", "",
                  "| Perturbation | Précision | Perte (points) | T10 |",
                  "|---|---|---|---|"]
        for r in g.itertuples():
            star = " ★" if r.nominal else ""
            ok = ("OK" if r.t10_ok else "ÉCHEC") if r.nominal else ""
            perte = "—" if r.perturbation == "propre" else \
                f"{100 * r.perte:+.1f} ± {100 * (r.perte_std or 0):.1f}"
            lines.append(f"| {r.perturbation}{star} | {r.acc:.3f} | {perte} | {ok} |")
        lines.append("")
    lines += ["- *bruit X dB* : bruit blanc, rapport signal/bruit X dB après filtrage "
              "(0 dB = bruit aussi fort que l'EEG).",
              f"- *clignements* : {config.T10_BLINK_RATE_HZ * 60:.0f} par minute, "
              f"{config.T10_BLINK_DURATION_S:.1f} s chacun, amplitude donnée à Fp1/Fp2 "
              "(FC : 15 %, C : 8 %).",
              "- *canal perdu* : électrode débranchée (signal plat). *réparé* : "
              "remplacé par la moyenne de ses voisines, ce qu'un système en ligne peut "
              "faire dès qu'il détecte un canal plat."]
    return "\n".join(lines) + "\n"


def plot(s, path):
    s = s[s.perturbation != "propre"]
    keys = list(s.groupby(["model", "config"], sort=False).groups)
    fig, axes = plt.subplots(1, len(keys), figsize=(6 * len(keys), 4.5),
                             squeeze=False, sharey=True)
    for ax, (m, c) in zip(axes[0], keys):
        g = s[(s.model == m) & (s.config == c)]
        colors = ["tab:red" if (r.nominal and not r.t10_ok) else
                  "tab:green" if r.nominal else "lightgrey" for r in g.itertuples()]
        ax.barh(g.perturbation, 100 * g.perte, xerr=100 * g.perte_std.fillna(0),
                color=colors)
        ax.axvline(100 * config.T10_MAX_DROP, ls="--", c="k", label="seuil T10")
        ax.axvline(0, c="grey", lw=0.8)
        ax.invert_yaxis()
        ax.set_xlabel("perte de précision (points)")
        ax.set_title(f"{m} - config {c}")
    axes[0][0].legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_example(d, path):
    """One trial of C3 (or the first channel): clean and the 3 perturbations."""
    X, ch = d["X"][:1].astype(np.float64), d["ch_names"]
    c = "C3" if "C3" in ch else ch[0]
    i = ch.index(c)
    t = config.TMIN + np.arange(X.shape[2]) / d["sfreq"]
    blink, raw_blink = add_blinks(X, ch, return_raw=True)
    curves = [("propre", X),
              (f"bruit {config.T10_NOISE_NOMINAL_DB} dB",
               add_noise(X, config.T10_NOISE_NOMINAL_DB,
                         reference_power=signal_power(d["X"]))),
              (f"clignements {config.T10_BLINK_NOMINAL_UV} µV (après filtre)", blink),
              (f"canal {c} perdu", drop_channel(X, ch, c))]
    fig, axes = plt.subplots(len(curves) + 1, 1, figsize=(9, 8), sharex=True)
    for ax, (name, Y) in zip(axes, curves):
        ax.plot(t, 1e6 * Y[0, i], lw=0.8)
        ax.set_ylabel("µV")
        ax.set_title(name, fontsize=9, loc="left")
    fp = "Fp1"
    axes[-1].plot(t, 1e6 * raw_blink[0, i], lw=0.8, c="tab:orange",
                  label=f"clignement brut sur {c}")
    axes[-1].set_title(f"clignement AVANT le filtre, sur {c} (sur {fp} : "
                       f"{config.T10_BLINK_NOMINAL_UV} µV)", fontsize=9, loc="left")
    axes[-1].set_xlabel("temps après la consigne (s)")
    axes[-1].set_ylabel("µV")
    fig.suptitle(f"Sujet S{d['subject']:03d}, électrode {c}, premier essai")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", type=int, nargs="+", default=None)
    p.add_argument("--classes", type=int, choices=sorted(config.CLASS_SETS), default=2)
    p.add_argument("--configs", nargs="+", default=[config.online_config_name()])
    p.add_argument("--models", nargs="+", choices=list(ALL_MODELS),
                   default=[config.online_model_name()])
    p.add_argument("--name", default="s7_t10")
    args = p.parse_args()

    classes = config.CLASS_SETS[args.classes]
    balance = args.classes > 2
    subjects = args.subjects or default_subjects(config.T10_SUBJECTS)
    print(f"T10 on {len(subjects)} subjects, classes {classes}, "
          f"configs {args.configs}, models {args.models}")
    rows, first = [], None
    for cfg in args.configs:
        datasets = []
        for s in subjects:
            ensure_epochs(s)
            datasets.append(load_epochs(s, cfg, classes=classes))
        first = first or datasets[0]
        rows += run(datasets, args.models, cfg, balance)

    df = pd.DataFrame(rows)
    s = summary(df)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS_DIR / f"{args.name}.csv", index=False, float_format="%.4f")
    (config.RESULTS_DIR / f"{args.name}.md").write_text(to_markdown(s, args.classes),
                                                       encoding="utf-8")
    plot(s, config.FIGURES_DIR / f"{args.name}.png")
    plot_example(first, config.FIGURES_DIR / f"{args.name}_exemple.png")
    print("\n" + s.to_string(index=False, float_format="%.3f"))
    print(f"\n-> {config.RESULTS_DIR / (args.name + '.md')}")


if __name__ == "__main__":
    main()
