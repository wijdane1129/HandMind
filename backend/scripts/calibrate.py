"""S7 - Calibrated online model for ONE new (demo) subject.

What a real session would do: the new person first performs 20 imagined
movements (calibration, ~2 min), then plays. Here the calibration trials are
the FIRST trials of the demo subject's recording, in time order; everything
after them is the "game" part, used for the evaluation.

    1. online windows (1 s, causal filter) of the 20 train subjects, each
       re-centred on its own mean                               (sources)
    2. the first 20 trials of the demo subject                  (calibration)
    3. RecenteredRiemann fitted on sources + calibration (weighted),
       predictions re-centred on the demo subject's mean
    4. bundle saved like an online model -> works with the real bridge

Usage (from backend/):
    python -m scripts.calibrate --subject 9                   # 3 classes (S7 choice), 20 trials
    python -m scripts.calibrate --subject 9 --classes 5 --n-calib 40
    python -m scripts.calibrate --all                         # the 10 demo subjects
    python -m scripts.calibrate --subject 9 --no-eval         # only save the model

-> models/calib_S009_riemann_B_3c.joblib  (+ T15 / T9 online report with --all)

The bridge, with the runs AFTER the calibration (printed by this script):
    python reader/lecteur.py --sujet 9 --runs 8 12 --attendre
    python -m handmind.server.pont_classifieur --modele ..\\models\\calib_S009_riemann_B_3c.joblib
"""

import argparse

import joblib
import numpy as np
import pandas as pd

from handmind import config
from handmind.calibration import RecenteredRiemann, calib_weight, first_trials
from handmind.preprocessing import get_channels
from scripts.train import (causal_recording, causal_windows,
                           online_windows_per_subject)


def calib_model_path(subject, model_name, config_name, n_classes):
    return (config.MODELS_DIR /
            f"calib_S{subject:03d}_{model_name}_{config_name}_{n_classes}c.joblib")


def run_starts(raw):
    """Start time (s) of each run in the concatenated recording."""
    bounds = [a["onset"] - raw.first_time for a in raw.annotations
              if "boundary" in a["description"].lower()]
    return [0.0] + sorted(bounds)


def calibrate_subject(subject, sources, config_name, classes,
                      n_calib=config.N_CALIB_TRIALS):
    """Fit the calibrated model of one subject.

    sources: [(subject, X, y)] online windows of the train subjects.
    Returns (bundle, recording) - recording = (data, events, raw) to evaluate.
    """
    if subject in [s for s, _, _ in sources]:
        raise ValueError(f"S{subject:03d} is a source subject")
    rec = causal_recording(subject, config_name)
    if rec is None:
        raise ValueError(f"S{subject:03d}: wrong sampling rate")
    data, events, raw = rec
    codes = [config.EVENT_ID[c] for c in classes]
    ev = events[np.isin(events[:, 2], codes)]
    last = first_trials(ev[:, 2], n_calib)
    calib_ev = ev[:last + 1]
    # calibration = everything up to the end of the last calibration trial
    calib_end_s = float(calib_ev[-1, 0] / config.SFREQ + config.TMAX)
    # keep exactly n_calib // k trials per class (the first ones)
    per = n_calib // len(classes)
    keep = np.concatenate([np.flatnonzero(calib_ev[:, 2] == c)[:per] for c in codes])
    X_cal, y_cal = causal_windows(data, config.SFREQ, calib_ev[np.sort(keep)],
                                  classes, balance=False)

    Xs = np.concatenate([X for _, X, _ in sources])
    ys = np.concatenate([y for _, _, y in sources])
    groups = np.concatenate([np.full(len(y), i) for i, (_, _, y) in enumerate(sources)])
    target = len(sources)
    w = calib_weight(len(ys), len(y_cal))
    model = RecenteredRiemann(target=target).fit(
        np.concatenate([Xs, X_cal]), np.concatenate([ys, y_cal]),
        groups=np.r_[groups, np.full(len(y_cal), target)],
        sample_weight=np.r_[np.ones(len(ys)), np.full(len(y_cal), w)])

    starts = run_starts(raw)
    runs_used = [r for r, t0 in zip(config.ALL_RUNS, starts) if t0 < calib_end_s]
    bundle = {
        "model": model,
        "model_name": "riemann_calibre",
        "classes": list(classes),
        "label_codes": codes,
        "ch_names": get_channels(config_name),
        "sfreq": config.SFREQ,
        "window_s": config.ONLINE_WINDOW_S,
        "train_subjects": [s for s, _, _ in sources],
        "config": config_name,
        "online": True,
        "calibrated_subject": subject,
        "n_calib": int(len(keep)),
        "calib_end_s": calib_end_s,
        "calib_runs": runs_used,
        "free_runs": [r for r in config.ALL_RUNS if r not in runs_used],
        "method": config.T9_PRIMARY_METHOD,
    }
    return bundle, rec


def evaluate(bundle, rec, base_bundle=None):
    """Online accuracy of the calibrated model on the part AFTER the
    calibration (and of the uncalibrated model on the same part)."""
    from scripts.eval_online import evaluate_recording

    data_all, events, raw = rec
    eeg = raw.copy().pick("eeg")
    cues = [(a["onset"] - raw.first_time, a["description"])
            for a in raw.annotations if a["description"] in config.EVENT_ID]
    out = {}
    for name, b in (("calibre", bundle), ("sans_calibration", base_bundle)):
        if b is None:
            continue
        r, lat = evaluate_recording(b, eeg.get_data(), raw.info["sfreq"],
                                    eeg.ch_names, cues,
                                    skip_before=bundle["calib_end_s"])
        out[name] = r
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--subject", type=int, nargs="+", default=None)
    p.add_argument("--all", action="store_true", help="the 10 demo subjects")
    p.add_argument("--classes", type=int, choices=sorted(config.CLASS_SETS),
                   default=config.ONLINE_CLASSES)
    p.add_argument("--config", default=config.online_config_name(),
                   choices=list(config.CHANNEL_CONFIGS))
    p.add_argument("--n-calib", type=int, default=config.N_CALIB_TRIALS)
    p.add_argument("--sources", type=int, nargs="+", default=None,
                   help="train subjects (default: first 20 of splits.json)")
    p.add_argument("--no-eval", action="store_true")
    args = p.parse_args()

    from handmind.split import demo_subjects
    from scripts.evaluate import default_subjects
    from scripts.train import online_model_path
    subjects = demo_subjects() if args.all else args.subject
    if not subjects:
        p.error("--subject N or --all")
    classes = config.CLASS_SETS[args.classes]
    src_ids = args.sources or default_subjects()
    print(f"Sources: {len(src_ids)} train subjects, classes {classes}")
    sources = online_windows_per_subject(src_ids, args.config, classes)

    base_path = online_model_path(config.online_model_name(), args.config, args.classes)
    base = joblib.load(base_path) if base_path.exists() else None
    if base is None and not args.no_eval:
        print(f"({base_path.name} not found: no comparison without calibration)")

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in subjects:
        bundle, rec = calibrate_subject(s, sources, args.config, classes, args.n_calib)
        path = calib_model_path(s, config.online_model_name(), args.config, args.classes)
        joblib.dump(bundle, path)
        print(f"S{s:03d}: {bundle['n_calib']} calibration trials, end at "
              f"{bundle['calib_end_s']:.1f} s (runs {bundle['calib_runs']}) -> {path.name}")
        print(f"       replay the free runs: python reader/lecteur.py --sujet {s} "
              f"--runs {' '.join(map(str, bundle['free_runs']))} --attendre")
        if args.no_eval:
            continue
        res = evaluate(bundle, rec, base)
        row = {"subject": s, "calib_end_s": bundle["calib_end_s"]}
        for name, r in res.items():
            row.update({f"{name}_{k}": r[k] for k in
                        ("online_raw_bal", "online_decision_bal", "online_raw",
                         "online_decision", "n_windows_online")})
        rows.append(row)
        msg = "  ".join(f"{n}: raw {r['online_raw_bal']:.3f} decision "
                        f"{r['online_decision_bal']:.3f}" for n, r in res.items())
        print(f"       balanced accuracy after calibration ({msg})")

    if rows:
        df = pd.DataFrame(rows)
        name = f"s7_calibration_en_ligne_{args.classes}c"
        config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        df.to_csv(config.RESULTS_DIR / f"{name}.csv", index=False, float_format="%.4f")
        write_markdown(df, args, config.RESULTS_DIR / f"{name}.md")
        print(f"-> {config.RESULTS_DIR / (name + '.md')}")


def write_markdown(df, args, path):
    k = args.classes
    has_base = "sans_calibration_online_raw_bal" in df
    lines = [f"# S7 - Calibration en ligne des sujets de démo ({k} classes)", "",
             f"{args.n_calib // k * k} premiers essais de chaque sujet de démo = calibration ; "
             "la précision est mesurée **uniquement après** la fin de la calibration, "
             "sur l'enregistrement rejoué morceau par morceau (comme le pont). "
             f"Précision équilibrée, hasard = {1 / k:.2f}.", "",
             "| Sujet | Fin calibration | " +
             ("Sans calibration (brut) | " if has_base else "") +
             "Calibré (brut) | " + ("Sans calibration (décision) | " if has_base else "") +
             "Calibré (décision) |",
             "|---|---|" + ("---|" if has_base else "") + "---|" +
             ("---|" if has_base else "") + "---|"]
    for r in df.itertuples():
        cells = [f"S{r.subject:03d}", f"{r.calib_end_s:.0f} s"]
        if has_base:
            cells.append(f"{r.sans_calibration_online_raw_bal:.3f}")
        cells.append(f"{r.calibre_online_raw_bal:.3f}")
        if has_base:
            cells.append(f"{r.sans_calibration_online_decision_bal:.3f}")
        cells.append(f"{r.calibre_online_decision_bal:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    m = df.mean(numeric_only=True)
    cells = ["**Moyenne**", ""]
    if has_base:
        cells.append(f"{m.sans_calibration_online_raw_bal:.3f}")
    cells.append(f"{m.calibre_online_raw_bal:.3f}")
    if has_base:
        cells.append(f"{m.sans_calibration_online_decision_bal:.3f}")
    cells.append(f"{m.calibre_online_decision_bal:.3f}")
    lines.append("| " + " | ".join(cells) + " |")
    if has_base:
        gain = m.calibre_online_raw_bal - m.sans_calibration_online_raw_bal
        lines += ["", f"Gain moyen de la calibration (brut) : {100 * gain:+.1f} points."]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
