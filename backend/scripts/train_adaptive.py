"""Train the adaptive online model (handmind/adaptive.py), the live default.

    python -m scripts.train_adaptive                 # the 95 train subjects, ~5 min
    python -m scripts.train_adaptive --subjects 1 2 3
    -> models/online_adaptatif_A_3c.joblib

Only the hand runs (4, 8, 12) are used. The demo subjects are refused.
"""

import argparse

import joblib
import numpy as np
from joblib import Parallel, delayed

from handmind import config
from handmind.adaptive import (AdaptiveBands, AdaptiveRiemann, BandsFilter,
                               person_features)
from handmind.calibration import covariances
from handmind.preprocessing import get_channels

MODEL_PATH = (config.MODELS_DIR / f"online_adaptatif_{config.ADAPTIVE_CONFIG}_"
              f"{config.ONLINE_CLASSES}c.joblib")


def one_person(subject):
    """[(features, centre, labels) per band] of one train subject, or None."""
    from handmind.data import get_events, load_physionet_raw
    from scripts.train import causal_windows

    raw = load_physionet_raw(subject, runs=config.RUNS_HANDS)
    if raw.info["sfreq"] != config.SFREQ:
        return None
    data = raw.get_data(picks=get_channels(config.ADAPTIVE_CONFIG))
    data = BandsFilter(config.SFREQ, len(data), config.ADAPTIVE_BANDS)(data)
    events, _ = get_events(raw)
    events[:, 0] -= raw.first_samp
    X, y = causal_windows(data, config.SFREQ, events,
                          config.CLASS_SETS[config.ONLINE_CLASSES],
                          starts=config.ADAPTIVE_TRAIN_STARTS,
                          window_s=config.ADAPTIVE_WINDOW_S)
    win = int(config.ADAPTIVE_WINDOW_S * config.SFREQ)
    everything = np.stack([data[:, a:a + win]
                           for a in range(0, data.shape[1] - win + 1, win)])
    n = len(config.ADAPTIVE_BANDS)
    return [(*person_features(covariances(x), covariances(e)), y)
            for x, e in zip(np.split(X, n, axis=1), np.split(everything, n, axis=1))]


def train_adaptive(subjects, n_jobs=2):
    from handmind.split import demo_subjects
    leak = set(subjects) & set(demo_subjects())
    if leak:
        raise SystemExit(f"demo subjects {sorted(leak)} must stay unseen")
    people = Parallel(n_jobs=n_jobs)(delayed(one_person)(s) for s in subjects)
    used = [s for s, p in zip(subjects, people) if p is not None]
    model = AdaptiveBands([AdaptiveRiemann(C=config.ADAPTIVE_C).fit(band)
                           for band in zip(*(p for p in people if p is not None))])
    classes = config.CLASS_SETS[config.ONLINE_CLASSES]
    return {
        "model": model, "model_name": "riemann_adaptatif",
        "classes": list(classes),
        "label_codes": [config.EVENT_ID[c] for c in classes],
        "ch_names": get_channels(config.ADAPTIVE_CONFIG),
        "sfreq": config.SFREQ, "window_s": config.ADAPTIVE_WINDOW_S,
        "bands": config.ADAPTIVE_BANDS,
        "threshold": config.ADAPTIVE_THRESHOLD,
        "smooth": config.ADAPTIVE_SMOOTH, "train_subjects": used,
        "config": config.ADAPTIVE_CONFIG, "online": True,
    }


def main():
    from handmind.split import train_subjects
    p = argparse.ArgumentParser()
    p.add_argument("--subjects", type=int, nargs="+", default=None)
    p.add_argument("--jobs", type=int, default=2)
    p.add_argument("--out", default=str(MODEL_PATH))
    args = p.parse_args()
    bundle = train_adaptive(args.subjects or train_subjects(), args.jobs)
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out)
    print(f"{len(bundle['train_subjects'])} subjects -> {args.out}")


if __name__ == "__main__":
    main()
