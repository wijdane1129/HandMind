"""S7 - Test T9 (part 2): gain of a short calibration of a new subject.

Leave-one-subject-out over the train subjects (as in S4), plus 20 labelled
trials of the left-out subject. 5 random draws of the 20 trials per subject;
every method is scored on the same remaining trials.

T9 (cahier, section 6), 2 classes:
    without calibration >= 60 %        (S4 result, recomputed here)
    calibration gain    >= +5 points   (primary method: recentrage_pooled)

Usage (from backend/):
    python -m scripts.evaluate_calibration                    # 95 train subjects, 2 classes, config B (~40 min)
    python -m scripts.evaluate_calibration --classes 3
    python -m scripts.evaluate_calibration --n-calib 10 20 40 # learning curve
    python -m scripts.evaluate_calibration --subjects 1 2 3 4 # quick check

Outputs:
    docs/results/s7_t9_<k>classes.csv / .md
    docs/figures/s7_t9_<k>classes.png     accuracy per method (+ curve if several --n-calib)
"""

import argparse

import matplotlib
import mne
matplotlib.use("Agg")
mne.set_log_level("WARNING")   # CSP prints every covariance otherwise
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from handmind import config  # noqa: E402
from handmind.calibration import METHODS, evaluate_calibration  # noqa: E402
from handmind.preprocessing import load_epochs  # noqa: E402
from scripts.evaluate import default_subjects, ensure_epochs  # noqa: E402

LABELS = {
    "sans_calibration": "sans calibration (S4)",
    "calibration_seule": "calibration seule",
    "pooled": "autres sujets + calibration",
    "recentrage": "recentrage (sans étiquettes)",
    "recentrage_pooled": "recentrage + calibration",
}


def per_subject(df):
    """Mean over the random draws -> one value per subject x method x n_calib."""
    return (df.groupby(["n_calib", "subject", "method"], sort=False)[["acc", "kappa"]]
            .mean().reset_index())


def verdict(ps, n_calib, primary=config.T9_PRIMARY_METHOD):
    g = ps[ps.n_calib == n_calib].pivot(index="subject", columns="method", values="acc")
    base = g["sans_calibration"].mean()
    gain = (g[primary] - g["sans_calibration"]).mean()
    return {"sans_calibration": base, "primary": g[primary].mean(), "gain": gain,
            "n_better": int((g[primary] > g["sans_calibration"]).sum()),
            "n": len(g), "base_ok": base >= config.T9_MIN_LOSO,
            "gain_ok": gain >= config.T9_MIN_GAIN}


def to_markdown(df, n_classes):
    ps = per_subject(df)
    nc = config.N_CALIB_TRIALS if config.N_CALIB_TRIALS in ps.n_calib.values \
        else int(ps.n_calib.iloc[0])
    v = verdict(ps, nc)
    k = n_classes
    lines = [f"# S7 - T9 : calibration courte d'un nouveau sujet ({k} classes)", "",
             f"Leave-one-subject-out sur {v['n']} sujets d'entraînement, config "
             f"{df.config.iloc[0]}. Pour chaque sujet « nouveau » : {nc} essais "
             f"étiquetés ({nc // k} par classe) servent à la calibration, tous les "
             f"autres au test. {df.repeat.nunique()} tirages des essais de "
             "calibration, moyenne par sujet. Toutes les méthodes sont notées sur les "
             "mêmes essais de test.", "",
             "## Verdict T9", "",
             "| Critère | Mesure | Seuil | Résultat |", "|---|---|---|---|"]
    if k == 2:
        lines.append(f"| Sans calibration | {v['sans_calibration']:.3f} | ≥ "
                     f"{config.T9_MIN_LOSO:.2f} | {'OK' if v['base_ok'] else 'ÉCHEC'} |")
    lines.append(f"| Gain de la calibration ({config.T9_PRIMARY_METHOD}) | "
                 f"{100 * v['gain']:+.1f} pts ({v['n_better']}/{v['n']} sujets "
                 f"améliorés) | ≥ +{100 * config.T9_MIN_GAIN:.0f} pts | "
                 f"{'OK' if v['gain_ok'] else 'ÉCHEC'} |")
    lines += ["", f"La méthode principale (`{config.T9_PRIMARY_METHOD}`) a été fixée "
              "avant de lancer l'évaluation, pour que le gain ne soit pas choisi a "
              "posteriori parmi les méthodes.", "",
              f"## Toutes les méthodes ({nc} essais de calibration)", "",
              "| Méthode | Précision | Kappa | Gain vs sans calibration |",
              "|---|---|---|---|"]
    g = ps[ps.n_calib == nc]
    base = g[g.method == "sans_calibration"].set_index("subject").acc
    for m in [x for x in METHODS if x in set(g.method)]:
        gm = g[g.method == m].set_index("subject")
        lines.append(f"| {LABELS[m]} | {gm.acc.mean():.3f} ± {gm.acc.std():.3f} | "
                     f"{gm.kappa.mean():.3f} | {100 * (gm.acc - base).mean():+.1f} pts |")
    lines += ["", "## Précision par sujet", ""]
    piv = g.pivot(index="subject", columns="method", values="acc")
    cols = [m for m in METHODS if m in piv.columns]
    lines.append("| Sujet | " + " | ".join(LABELS[m] for m in cols) + " |")
    lines.append("|---" * (len(cols) + 1) + "|")
    for s, row in piv[cols].iterrows():
        lines.append(f"| S{s:03d} | " + " | ".join(f"{x:.2f}" for x in row) + " |")
    if ps.n_calib.nunique() > 1:
        lines += ["", "## Courbe d'apprentissage (précision moyenne)", "",
                  "| Essais de calibration | " + " | ".join(LABELS[m] for m in cols) + " |",
                  "|---" * (len(cols) + 1) + "|"]
        for n, gn in ps.groupby("n_calib"):
            means = gn.groupby("method").acc.mean()
            lines.append(f"| {n} | " + " | ".join(f"{means[m]:.3f}" for m in cols) + " |")
    lines += ["", "- *recentrage* : les matrices de covariance de chaque personne sont "
              "recentrées sur leur moyenne (Zanini et al., 2018). La moyenne du nouveau "
              "sujet vient de ses essais de calibration, sans utiliser leurs étiquettes.",
              "- *+ calibration* : les essais de calibration étiquetés sont ajoutés à "
              f"l'entraînement ; ensemble ils pèsent {config.CALIB_SOURCE_SHARE:g} × tous les "
              "autres sujets réunis (poids choisi sur les 20 premiers sujets "
              "d'entraînement, vérifié sur les 75 autres)."]
    return "\n".join(lines) + "\n"


def plot(df, path, n_classes):
    ps = per_subject(df)
    curve = ps.n_calib.nunique() > 1
    fig, axes = plt.subplots(1, 2 if curve else 1, figsize=(12 if curve else 7, 4.5),
                             squeeze=False)
    nc = config.N_CALIB_TRIALS if config.N_CALIB_TRIALS in ps.n_calib.values \
        else int(ps.n_calib.iloc[0])
    g = ps[ps.n_calib == nc]
    cols = [m for m in METHODS if m in set(g.method)]
    ax = axes[0][0]
    ax.boxplot([g[g.method == m].acc for m in cols])
    ax.set_xticks(range(1, len(cols) + 1), [LABELS[m] for m in cols], rotation=20,
                  ha="right", fontsize=8)
    ax.axhline(1 / n_classes, ls=":", c="grey", label="hasard")
    if n_classes == 2:
        ax.axhline(config.T9_MIN_LOSO, ls="--", c="tab:red", label="seuil T9 (60 %)")
    ax.set_ylabel("précision (essais de test)")
    ax.set_title(f"{nc} essais de calibration, {n_classes} classes")
    ax.legend(fontsize=8)
    if curve:
        ax = axes[0][1]
        for m in cols:
            c = ps[ps.method == m].groupby("n_calib").acc.mean()
            ax.plot(c.index, c.values, marker="o", label=LABELS[m])
        ax.set_xlabel("essais de calibration du nouveau sujet")
        ax.set_ylabel("précision moyenne")
        ax.legend(fontsize=8)
        ax.set_title("Courbe d'apprentissage")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", type=int, nargs="+", default=None)
    p.add_argument("--classes", type=int, choices=sorted(config.CLASS_SETS), default=2)
    p.add_argument("--config", default=config.online_config_name(),
                   choices=list(config.CHANNEL_CONFIGS))
    p.add_argument("--n-calib", type=int, nargs="+", default=[config.N_CALIB_TRIALS])
    p.add_argument("--repeats", type=int, default=config.N_CALIB_REPEATS)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--jobs", type=int, default=2, help="subjects evaluated in parallel")
    args = p.parse_args()
    if "sans_calibration" not in args.methods:
        args.methods = ["sans_calibration"] + args.methods

    classes = config.CLASS_SETS[args.classes]
    subjects = args.subjects or default_subjects(config.T9_SUBJECTS)
    datasets = []
    for s in subjects:
        ensure_epochs(s)
        datasets.append(load_epochs(s, args.config, classes=classes))
    print(f"T9 calibration: {len(subjects)} subjects, {classes}, config {args.config}")

    rows = []
    for n in args.n_calib:
        for r in evaluate_calibration(datasets, args.methods, n_calib=n,
                                      n_repeats=args.repeats, balance=args.classes > 2,
                                      n_jobs=args.jobs):
            r.update(config=args.config, n_calib=n)
            rows.append(r)
        print(f"  {n} trials: done")
    df = pd.DataFrame(rows)
    name = f"s7_t9_{args.classes}classes"
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.RESULTS_DIR / f"{name}.csv", index=False, float_format="%.4f")
    md = to_markdown(df, args.classes)
    (config.RESULTS_DIR / f"{name}.md").write_text(md, encoding="utf-8")
    plot(df, config.FIGURES_DIR / f"{name}.png", args.classes)
    print(md)
    print(f"-> {config.RESULTS_DIR / (name + '.md')}")


if __name__ == "__main__":
    main()
