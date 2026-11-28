"""S7 - Should the demo use 5 classes, or go back to 3 (repos, left, right)?

Priority rule of the cahier (section 5): "if the planning slips, keep 2
classes (L/R) + rest and drop the 5 classes. A 3-state demo that works is
better than a 5-state demo that does not."

The rule is made measurable here (thresholds in config, fixed in S7):
    5 classes are kept only if BOTH
      1. T7 passes: 5 classes, intra-subject, config B, chosen model >= 40 %
      2. online on the demo subjects, balanced accuracy
         >= 1.5 x chance (0.30 with 5 classes)
    otherwise -> 3 classes.
For the online score, the calibrated result (S7) is used if it exists,
because the final demo uses the calibration; otherwise the S6 result.

Usage (from backend/):
    python -m scripts.choose_classes
    python -m scripts.choose_classes --online-5c ../docs/results/s6_t15_5c.csv
-> docs/results/s7_choix_classes.md  (then set config.ONLINE_CLASSES)
"""

import argparse
from pathlib import Path

import pandas as pd

from handmind import config

R = config.RESULTS_DIR


def first_existing(*names):
    for n in names:
        if (R / n).exists():
            return R / n
    return None


def intra_5c(path):
    """T7: mean intra-subject 5-class accuracy of the chosen model, config B."""
    if path is None:
        return None
    df = pd.read_csv(path)
    g = df[(df.model == config.online_model_name()) &
           (df.config == config.online_config_name())]
    return float(g.acc_mean.mean()) if len(g) else None


def online_bal(path, column=None):
    """Mean online balanced accuracy (decision = what the avatar does)."""
    if path is None:
        return None
    df = pd.read_csv(path)
    for col in ([column] if column else []) + ["calibre_online_decision_bal",
                                               "online_decision_bal"]:
        if col in df:
            return float(df[col].mean())
    return None


def decide(t7, online5, online3=None):
    """Return (n_classes, reasons)."""
    reasons = []
    chance5 = 1 / 5
    ok7 = t7 is not None and t7 >= config.T7_MIN_ACC
    ok_on = online5 is not None and online5 >= config.ONLINE_MIN_RATIO_TO_CHANCE * chance5
    reasons.append(
        "T7 (5 classes intra-sujet, config B) : " +
        ("non mesuré" if t7 is None else
         f"{t7:.3f} {'≥' if ok7 else '<'} {config.T7_MIN_ACC:.2f} -> "
         f"{'OK' if ok7 else 'ÉCHEC'}"))
    reasons.append(
        "En ligne, 5 classes (précision équilibrée des décisions) : " +
        ("non mesuré" if online5 is None else
         f"{online5:.3f} soit {online5 / chance5:.2f} × le hasard "
         f"({'≥' if ok_on else '<'} {config.ONLINE_MIN_RATIO_TO_CHANCE} ×) -> "
         f"{'OK' if ok_on else 'ÉCHEC'}"))
    if online3 is not None:
        reasons.append(f"Pour information, en ligne 3 classes : {online3:.3f} soit "
                       f"{online3 / (1 / 3):.2f} × le hasard.")
    return (5 if ok7 and ok_on else 3), reasons


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--intra-5c", default=None, help="CSV of evaluate --classes 5")
    p.add_argument("--online-5c", default=None, help="CSV of eval_online / calibrate, 5 classes")
    p.add_argument("--online-3c", default=None)
    args = p.parse_args()

    f7 = Path(args.intra_5c) if args.intra_5c else first_existing("s4_5classes.csv")
    f5 = Path(args.online_5c) if args.online_5c else first_existing(
        "s7_calibration_en_ligne_5c.csv", "s6_t15_5c.csv")
    f3 = Path(args.online_3c) if args.online_3c else first_existing(
        "s7_calibration_en_ligne_3c.csv", "s6_t15_3c.csv")
    t7, on5, on3 = intra_5c(f7), online_bal(f5), online_bal(f3)
    n, reasons = decide(t7, on5, on3)

    lines = ["# S7 - 3 ou 5 classes ?", "",
             "Règle de priorité du cahier (section 5) : une démo à 3 états qui marche "
             "vaut mieux qu'une démo à 5 états qui ne marche pas. Critères fixés en S7 : "
             f"T7 ≥ {100 * config.T7_MIN_ACC:.0f} % **et** précision en ligne ≥ "
             f"{config.ONLINE_MIN_RATIO_TO_CHANCE} × le hasard.", "",
             *[f"- {r}" for r in reasons], "",
             f"## Décision : **{n} classes**" +
             ("" if n == 5 else " (repos, main gauche, main droite)"), "",
             "Sources :",
             f"- T7 : `{f7.name if f7 else 'manquant - python -m scripts.evaluate --classes 5'}`",
             f"- en ligne 5 classes : `{f5.name if f5 else 'manquant'}`",
             f"- en ligne 3 classes : `{f3.name if f3 else 'manquant'}`", "",
             f"À reporter dans `config.ONLINE_CLASSES` (actuellement "
             f"{config.ONLINE_CLASSES}). Les deux modèles restent disponibles : le pont "
             "peut toujours être lancé en 5 classes avec `--modele`."]
    R.mkdir(parents=True, exist_ok=True)
    (R / "s7_choix_classes.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    if n != config.ONLINE_CLASSES:
        print(f"\n!! Set ONLINE_CLASSES = {n} in backend/handmind/config.py")


if __name__ == "__main__":
    main()
