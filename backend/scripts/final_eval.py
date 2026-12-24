"""S9 - Final evaluation on the 10 demo subjects + the report figures.

The 10 demo subjects were put aside in week 1 and never used to train or
tune anything. This is the first time their trials are used for a score
(the online replay of S6 only used them as "new people").

Three protocols, per subject x configuration (A/B/C) x model:

  intra     5-fold CV on the demo subject itself ("with calibration", as S3/S4)
  inter     model trained on the train subjects, tested on all trials of the
            demo subject ("without calibration", as the S6 demo)
  calibre   inter + 20 labelled trials of the demo subject (S7 method
            recentrage_pooled, Riemann only), tested on the other trials

Online numbers (the avatar) come from the replay scripts, run before:
    python -m scripts.eval_online --all --name s9              (inter, online)
    python -m scripts.calibrate --all                          (calibrated, online)

Usage (from backend/):
    python -m scripts.final_eval                       # 2 and 3 classes, A/B/C, 3 models
    python -m scripts.final_eval --classes 2 3 5
    python -m scripts.final_eval --configs B C --models riemann csp_lda
    python -m scripts.final_eval --skip intra          # only inter + calibre

Outputs:
    docs/results/s9_<protocol>_<k>classes.csv
    docs/results/s9_final.md
    docs/figures/s9_par_configuration_<k>c.png
    docs/figures/s9_par_modele_<k>c.png
    docs/figures/s9_par_sujet_<k>c.png
"""

import argparse
import time

import matplotlib
import mne
matplotlib.use("Agg")
mne.set_log_level("WARNING")   # CSP prints every covariance otherwise
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import accuracy_score, cohen_kappa_score  # noqa: E402

from handmind import config  # noqa: E402
from handmind.calibration import calib_split, covariances, fit_method  # noqa: E402
from handmind.evaluation import balance_classes, chance_level, evaluate_subject  # noqa: E402
from handmind.models import ALL_MODELS, MODELS, make_model  # noqa: E402
from handmind.preprocessing import load_epochs  # noqa: E402
from handmind.split import demo_subjects  # noqa: E402
from scripts.evaluate import default_subjects, ensure_epochs  # noqa: E402

PROTOCOLS = ["intra", "inter", "calibre"]
LABELS = {"intra": "intra-sujet (5 plis)", "inter": "inter-sujets (sans calibration)",
          "calibre": "inter + 20 essais (calibré)"}


# ---------------------------------------------------------------------------
# The three protocols
# ---------------------------------------------------------------------------
def run_intra(demo, models, balance):
    rows = []
    for d in demo:
        rs, _ = evaluate_subject(d, models, balance=balance)
        for r in rs:
            rows.append({"subject": r["subject"], "model": r["model"],
                         "acc": r["acc_mean"], "kappa": r["kappa_mean"],
                         "n_trials": r["n_trials"], "chance_p05": r["chance_p05"]})
    return rows


def _prep(datasets, balance):
    out = []
    for d in datasets:
        X, y = (balance_classes(d["X"], d["y"]) if balance else (d["X"], d["y"]))
        out.append((d["subject"], np.asarray(X, dtype=np.float64), y))
    return out


def run_inter(train, demo, models, balance):
    """One model per (model, config), trained ONCE on all train subjects."""
    tr = _prep(train, balance)
    Xtr = np.concatenate([X for _, X, _ in tr])
    ytr = np.concatenate([y for _, _, y in tr])
    n_classes = len(np.unique(ytr))
    rows = []
    for m in models:
        t0 = time.perf_counter()
        model = make_model(m, Xtr.shape[1]).fit(Xtr, ytr)
        for s, X, y in _prep(demo, balance):
            pred = model.predict(X)
            rows.append({"subject": s, "model": m, "acc": accuracy_score(y, pred),
                         "kappa": cohen_kappa_score(y, pred), "n_trials": len(y),
                         "chance_p05": chance_level(len(y), n_classes)})
        print(f"    inter {m}: {time.perf_counter() - t0:.0f} s")
    return rows


def run_calibrated(train, demo, balance, n_calib=config.N_CALIB_TRIALS,
                   n_repeats=config.N_CALIB_REPEATS,
                   method=config.T9_PRIMARY_METHOD):
    """S7 method, Riemann only. Scored on the trials NOT used to calibrate."""
    sources = [(covariances(X), y) for _, X, y in _prep(train, balance)]
    n_classes = len(np.unique(np.concatenate([y for _, y in sources])))
    rows = []
    for s, X, y in _prep(demo, balance):
        X = covariances(X)
        accs, kaps = [], []
        for r in range(n_repeats):
            cal, test = calib_split(y, n_calib, seed=config.RANDOM_SEED + r)
            model = fit_method(method, sources, X[cal], y[cal])
            pred = model.predict(X[test])
            accs.append(accuracy_score(y[test], pred))
            kaps.append(cohen_kappa_score(y[test], pred))
        rows.append({"subject": s, "model": "riemann", "acc": float(np.mean(accs)),
                     "kappa": float(np.mean(kaps)), "n_trials": len(test),
                     "chance_p05": chance_level(len(test), n_classes)})
        print(f"    calibre S{s:03d}: {np.mean(accs):.3f}")
    return rows


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def summary_table(df):
    g = df.groupby(["protocol", "config", "model"], sort=False)
    out = g.agg(acc=("acc", "mean"), acc_std=("acc", "std"),
                kappa=("kappa", "mean"), n=("subject", "nunique")).reset_index()
    above = df.assign(a=df.acc > df.chance_p05).groupby(
        ["protocol", "config", "model"], sort=False).a.sum().values
    out["above_chance"] = above
    return out


def online_scores(k):
    """Online balanced accuracy per demo subject, if the replay scripts ran."""
    out = {}
    f = config.RESULTS_DIR / "s9_t15.csv"
    if f.exists():
        d = pd.read_csv(f)
        d = d[d.n_classes == k]     # the online model has ONE class count
        if len(d):
            out["en ligne (sans calibration)"] = d.set_index("subject").online_decision_bal
    f = config.RESULTS_DIR / f"s7_calibration_en_ligne_{k}c.csv"
    if f.exists():
        d = pd.read_csv(f)
        out["en ligne (calibré)"] = d.set_index("subject").calibre_online_decision_bal
    return out


def to_markdown(results, n_demo=config.N_DEMO_SUBJECTS,
                n_train=config.N_FINAL_TRAIN_SUBJECTS):
    lines = [f"# S9 - Évaluation finale sur les {n_demo} sujets de démonstration", "",
             f"Les {n_demo} sujets de démo ont été mis de côté en semaine 1 et n'ont jamais "
             "servi à entraîner ni à régler un modèle. Moyenne ± écart-type sur les "
             "sujets ; « > hasard » = nombre de sujets au-dessus du seuil de hasard "
             "binomial (p < 0,05).", "",
             "- **intra** : validation croisée 5 plis sur le sujet lui-même (avec "
             "calibration complète) ;",
             f"- **inter** : modèle entraîné sur {n_train} sujets "
             "d'entraînement, testé sur le sujet de démo (sans calibration) ;",
             f"- **calibré** : inter + {config.N_CALIB_TRIALS} essais du sujet "
             f"(méthode S7 `{config.T9_PRIMARY_METHOD}`, Riemann), testé sur les autres "
             "essais.", ""]
    for k, df in results.items():
        s = summary_table(df)
        chance = 1 / k
        lines += [f"## {k} classes ({', '.join(config.CLASS_SETS[k])}) — hasard {chance:.2f}",
                  "", "| Protocole | Config | Modèle | Précision | Kappa | > hasard |",
                  "|---|---|---|---|---|---|"]
        for r in s.itertuples():
            lines.append(f"| {r.protocol} | {r.config} | {r.model} | "
                         f"{r.acc:.3f} ± {(r.acc_std if r.acc_std == r.acc_std else 0):.3f}"
                         f" | {r.kappa:.3f} | {r.above_chance}/{r.n} |")
        cfg, mod = config.online_config_name(), config.online_model_name()
        piv = df[(df.config == cfg) & (df.model == mod)].pivot_table(
            index="subject", columns="protocol", values="acc")
        piv = piv[[c for c in PROTOCOLS if c in piv.columns]]
        on = online_scores(k)
        lines += ["", f"### Par sujet ({mod}, config {cfg})", "",
                  "| Sujet | " + " | ".join(piv.columns) +
                  "".join(f" | {n}" for n in on) + " |",
                  "|---" * (len(piv.columns) + len(on) + 1) + "|"]
        for subj, row in piv.iterrows():
            cells = [f"{v:.2f}" for v in row.values]
            cells += [f"{o[subj]:.2f}" if subj in o.index else "—" for o in on.values()]
            lines.append(f"| S{subj:03d} | " + " | ".join(cells) + " |")
        if on:
            lines += ["", "Colonnes *en ligne* : précision **équilibrée** des décisions "
                      "de l'avatar (fenêtres de 1 s rejouées, après seuil et vote), "
                      "fichiers `s9_t15.csv` et `s7_calibration_en_ligne_*.csv`."]
        lines.append("")
    return "\n".join(lines)


def plot_by_config(df, k, path):
    prots = [p for p in PROTOCOLS if p in set(df.protocol) and p != "calibre"]
    models = list(dict.fromkeys(df.model))
    configs = sorted(df.config.unique())
    fig, axes = plt.subplots(1, len(prots), figsize=(5.5 * len(prots), 4.2),
                             squeeze=False, sharey=True)
    w = 0.8 / len(models)
    for ax, p in zip(axes[0], prots):
        g = df[df.protocol == p].groupby(["config", "model"]).acc
        mean, std = g.mean(), g.std()
        for j, m in enumerate(models):
            x = np.arange(len(configs)) + j * w - 0.4 + w / 2
            ax.bar(x, [mean.get((c, m), np.nan) for c in configs], w,
                   yerr=[std.get((c, m), 0) for c in configs], label=m, capsize=2)
        ax.axhline(1 / k, ls=":", c="grey", label="hasard")
        ax.set_xticks(range(len(configs)),
                      [f"{c} ({len(config.CHANNEL_CONFIGS[c])} can.)" for c in configs])
        ax.set_title(LABELS[p])
    axes[0][0].set_ylabel("précision")
    axes[0][0].legend(fontsize=8)
    for ax in axes[0]:
        ax.set_ylim(0, 1.05)
    fig.suptitle(f"Précision par configuration — {df.subject.nunique()} sujets "
                 f"de démo, {k} classes")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_by_model(df, k, path):
    cfg = config.online_config_name()
    d = df[df.config == cfg]
    models = list(dict.fromkeys(d.model))
    prots = [p for p in PROTOCOLS if p in set(d.protocol)]
    fig, ax = plt.subplots(figsize=(7, 4.2))
    w = 0.8 / len(prots)
    for j, p in enumerate(prots):
        g = d[d.protocol == p].groupby("model").acc
        x = np.arange(len(models)) + j * w - 0.4 + w / 2
        ax.bar(x, [g.mean().get(m, np.nan) for m in models], w,
               yerr=[g.std().get(m, 0) for m in models], label=LABELS[p], capsize=2)
    ax.axhline(1 / k, ls=":", c="grey", label="hasard")
    ax.set_xticks(range(len(models)), models)
    ax.set_ylabel("précision")
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=8, ncol=2, loc="upper center")
    ax.set_title(f"Précision par modèle — config {cfg}, {k} classes")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_by_subject(df, k, path):
    cfg, mod = config.online_config_name(), config.online_model_name()
    d = df[(df.config == cfg) & (df.model == mod)]
    piv = d.pivot_table(index="subject", columns="protocol", values="acc")
    piv = piv[[c for c in PROTOCOLS if c in piv.columns]]
    for name, s in online_scores(k).items():
        piv[name] = s
    cols = list(piv.columns)
    fig, ax = plt.subplots(figsize=(max(8, 1.1 * len(piv)), 4.2))
    w = 0.8 / len(cols)
    for j, c in enumerate(cols):
        ax.bar(np.arange(len(piv)) + j * w - 0.4 + w / 2, piv[c], w,
               label=LABELS.get(c, c))
    ax.axhline(1 / k, ls=":", c="grey", label="hasard")
    ax.set_xticks(range(len(piv)), [f"S{s:03d}" for s in piv.index])
    ax.set_ylabel("précision")
    ax.set_ylim(0, 1.25)
    ax.legend(fontsize=7, ncol=3, loc="upper center")
    ax.set_title(f"Précision par sujet de démo — {mod}, config {cfg}, {k} classes")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--classes", type=int, nargs="+", default=[2, 3],
                   choices=sorted(config.CLASS_SETS))
    p.add_argument("--configs", nargs="+", default=["A", "B", "C"])
    p.add_argument("--models", nargs="+", choices=list(ALL_MODELS), default=list(MODELS))
    p.add_argument("--n-train", type=int, default=config.N_FINAL_TRAIN_SUBJECTS)
    p.add_argument("--skip", nargs="*", default=[], choices=PROTOCOLS)
    p.add_argument("--demo", type=int, nargs="+", default=None,
                   help="default: the 10 demo subjects of splits.json")
    p.add_argument("--train", type=int, nargs="+", default=None)
    args = p.parse_args()

    demo_ids = args.demo or demo_subjects()
    train_ids = args.train or default_subjects(args.n_train)
    leak = set(demo_ids) & set(train_ids)
    if leak:
        raise SystemExit(f"demo subjects in the training set: {sorted(leak)}")
    print(f"Demo: {demo_ids}\nTrain ({len(train_ids)}): {train_ids}")
    for s in demo_ids + train_ids:
        ensure_epochs(s)

    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    results = {}
    for k in args.classes:
        classes = config.CLASS_SETS[k]
        balance = k > 2
        frames = []
        for cfg in args.configs:
            print(f"\n== {k} classes, config {cfg} ==")
            demo = [load_epochs(s, cfg, classes=classes) for s in demo_ids]
            train = None
            if {"inter", "calibre"} - set(args.skip):
                train = [load_epochs(s, cfg, classes=classes) for s in train_ids]
            for prot in PROTOCOLS:
                if prot in args.skip:
                    continue
                print(f"  {prot} ...")
                if prot == "intra":
                    rows = run_intra(demo, args.models, balance)
                elif prot == "inter":
                    rows = run_inter(train, demo, args.models, balance)
                else:
                    rows = run_calibrated(train, demo, balance)
                f = pd.DataFrame(rows).assign(protocol=prot, config=cfg, n_classes=k)
                frames.append(f)
            del train
        df = pd.concat(frames, ignore_index=True)
        for prot, g in df.groupby("protocol"):
            g.to_csv(config.RESULTS_DIR / f"s9_{prot}_{k}classes.csv", index=False,
                     float_format="%.4f")
        results[k] = df
        plot_by_config(df, k, config.FIGURES_DIR / f"s9_par_configuration_{k}c.png")
        plot_by_model(df, k, config.FIGURES_DIR / f"s9_par_modele_{k}c.png")
        plot_by_subject(df, k, config.FIGURES_DIR / f"s9_par_sujet_{k}c.png")
        print(summary_table(df).to_string(index=False, float_format="%.3f"))

    md = to_markdown(results, len(demo_ids), len(train_ids))
    (config.RESULTS_DIR / "s9_final.md").write_text(md, encoding="utf-8")
    print(f"\n-> {config.RESULTS_DIR / 's9_final.md'} + docs/figures/s9_*.png")


if __name__ == "__main__":
    main()
