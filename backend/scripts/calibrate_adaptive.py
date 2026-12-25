"""Calibrate the adaptive model on one person's first run (R04, ~2 minutes).

    python -m scripts.calibrate_adaptive --all        # the 10 demo subjects
    python -m scripts.calibrate_adaptive --subject 72
    -> models/calib_adaptatif_S072_A_3c.joblib

The bridge uses this file by itself when the runs being played do NOT include
the calibration run: a model is never scored on what it learned from.
"""

import argparse

import joblib
import numpy as np

from handmind import config
from handmind.adaptive import BandsFilter


def calib_path(subject):
    return (config.MODELS_DIR / f"calib_adaptatif_S{subject:03d}_"
            f"{config.ADAPTIVE_CONFIG}_{config.ONLINE_CLASSES}c.joblib")


def calibrate(bundle, subject, runs=tuple(config.ADAPTIVE_CALIB_RUNS)):
    from handmind.data import get_events, load_physionet_raw
    from scripts.train import causal_windows

    if subject in bundle["train_subjects"]:
        raise ValueError(f"S{subject:03d} was used to train the model")
    model, X, y, n = bundle["model"].session(), [], [], 0
    win = int(bundle["window_s"] * config.SFREQ)
    for run in runs:
        raw = load_physionet_raw(subject, runs=[run])
        data = raw.get_data(picks=bundle["ch_names"])
        data = BandsFilter(config.SFREQ, len(data), bundle["bands"])(data)
        events, _ = get_events(raw)
        events[:, 0] -= raw.first_samp
        # same updates of the centre as live: one window every 250 ms
        for a in range(0, data.shape[1] - win + 1, int(config.ONLINE_STEP_S * config.SFREQ)):
            model.adapt(data[None, :, a:a + win])
        x, labels = causal_windows(data, config.SFREQ, events, bundle["classes"],
                                   starts=config.ADAPTIVE_TRAIN_STARTS,
                                   window_s=bundle["window_s"], balance=False)
        n += data.shape[1]
        X.append(x)
        y.append(labels)
    model.calibrate(np.concatenate(X), np.concatenate(y))
    return {**bundle, "model": model, "model_name": "riemann_adaptatif_calibre",
            "calibrated_subject": subject, "calib_runs": list(runs),
            "calib_end_s": n / config.SFREQ}   # eval_online scores only what follows


def main():
    from handmind.split import demo_subjects
    from scripts.train_adaptive import MODEL_PATH
    p = argparse.ArgumentParser()
    p.add_argument("--subject", type=int, nargs="+", default=None)
    p.add_argument("--all", action="store_true", help="the 10 demo subjects")
    args = p.parse_args()
    subjects = demo_subjects() if args.all else args.subject
    if not subjects:
        p.error("--subject N or --all")
    bundle = joblib.load(MODEL_PATH)
    for s in subjects:
        joblib.dump(calibrate(bundle, s), calib_path(s))
        print(f"S{s:03d} calibrated on runs {config.ADAPTIVE_CALIB_RUNS} -> {calib_path(s).name}")


if __name__ == "__main__":
    main()
