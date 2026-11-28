"""S7 - Test T10: robustness to noise, eye blinks and a lost electrode.

Question answered: the model was trained on clean signals. What happens when
the signal it receives is dirty, as with a real headset?

Three perturbations of the TEST trials (the model never sees them in
training, like in real life where the artefacts arrive after calibration):

    add_noise      white noise at a given signal-to-noise ratio (dB)
    add_blinks     eye blinks: a slow (~0.3 s) frontal wave, strongest at
                   Fp1/Fp2 and fading towards the back of the head
    drop_channel   one electrode disconnected (flat signal), optionally
                   repaired by the mean of its neighbours (interpolation)

Why the artefacts are filtered here: in reality they are added to the
signal BEFORE the 8-30 Hz band-pass. The saved epochs are already filtered.
The filter is linear, so

    filter(clean + artefact) = filter(clean) + filter(artefact)
                             = saved epoch    + filter(artefact)

-> we only need to filter the artefact. A blink is mostly below 4 Hz, so
the band-pass removes most of it: that is exactly what T10 measures.

Criterion T10 (cahier, section 6): accuracy loss <= 10 points.
"""

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold

from . import config
from .preprocessing import filter_signal

# Neighbours used to repair a lost electrode (10-10 system, config B area).
NEIGHBOURS = {
    "C3": ["FC3", "C5", "C1", "CP3"],
    "C4": ["FC4", "C6", "C2", "CP4"],
    "Cz": ["FCz", "C1", "C2", "CPz"],
    "C1": ["FC1", "C3", "Cz", "CP1"],
    "C2": ["FC2", "Cz", "C4", "CP2"],
    "FCz": ["FC1", "FC2", "Cz"],
    "CPz": ["CP1", "CP2", "Cz"],
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _filter_like_epochs(artefact, sfreq):
    """Same band-pass + notch as the saved epochs (S2), applied per trial.

    artefact: (n_trials, n_channels, n_times). filter_signal works on
    (n_channels, n_times), so we stack the trials end to end on the time
    axis, filter once, and cut back (faster than one call per trial; the
    tiny edge effect between trials is negligible for an artefact).
    """
    n_tr, n_ch, n_t = artefact.shape
    flat = artefact.transpose(1, 0, 2).reshape(n_ch, n_tr * n_t)
    out = filter_signal(flat, sfreq)
    return out.reshape(n_ch, n_tr, n_t).transpose(1, 0, 2)


def signal_power(X):
    """Mean power per channel of the (filtered) epochs, shape (n_channels,)."""
    return np.mean(np.asarray(X, dtype=np.float64) ** 2, axis=(0, 2))


def _row(ch):
    """Electrode row of a 10-10 name: 'Fp1'->'Fp', 'FC3'->'FC', 'Cz'->'C'."""
    for prefix in sorted(config.BLINK_ROW_GAIN, key=len, reverse=True):
        if ch.startswith(prefix):
            return prefix
    return "O"


def blink_gains(ch_names):
    """How much of a frontal blink reaches each electrode (0-1)."""
    return np.array([config.BLINK_ROW_GAIN[_row(c)] for c in ch_names])


# ---------------------------------------------------------------------------
# Perturbations (all return a NEW array, X is never modified)
# ---------------------------------------------------------------------------
def add_noise(X, snr_db, sfreq=config.SFREQ, seed=config.RANDOM_SEED,
              reference_power=None):
    """Add white noise, then band-pass it like the epochs.

    snr_db : signal-to-noise ratio of the FILTERED signal, per channel.
        20 dB = noise 100x weaker than the EEG (almost clean), 0 dB = noise
        as strong as the EEG.
    reference_power : power per channel defining "the signal" (default: the
        power of X itself). Pass the training-set power to keep the same
        noise level across folds.
    """
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    noise = _filter_like_epochs(rng.normal(0.0, 1.0, X.shape), sfreq)
    p_sig = signal_power(X) if reference_power is None else np.asarray(reference_power)
    p_noise = signal_power(noise)
    scale = np.sqrt(p_sig / (p_noise * 10 ** (snr_db / 10.0)))
    return X + noise * scale[None, :, None]


def blink_waveform(sfreq=config.SFREQ, duration_s=config.T10_BLINK_DURATION_S):
    """One blink: a smooth positive bump (half cosine), peak = 1."""
    n = max(2, int(round(duration_s * sfreq)))
    return np.sin(np.linspace(0, np.pi, n)) ** 2


def add_blinks(X, ch_names, amplitude_uv=config.T10_BLINK_NOMINAL_UV,
               rate_hz=config.T10_BLINK_RATE_HZ, sfreq=config.SFREQ,
               seed=config.RANDOM_SEED, return_raw=False):
    """Add eye blinks at random times (Poisson process), filtered like the epochs.

    The blink has `amplitude_uv` at Fp1/Fp2 and is attenuated on the other
    electrodes by blink_gains(). Config B (motor cortex) has no frontal
    electrode: FC* receive 15 % of the blink, C* 8 %.
    return_raw=True also returns the unfiltered artefact (for the figures).
    """
    X = np.asarray(X, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n_tr, n_ch, n_t = X.shape
    wave = blink_waveform(sfreq)
    gains = blink_gains(ch_names) * amplitude_uv * 1e-6       # volts
    artefact = np.zeros_like(X)
    duration = n_t / sfreq
    for i in range(n_tr):
        n_blinks = rng.poisson(rate_hz * duration)
        for start in rng.integers(-len(wave) + 1, n_t, size=n_blinks):
            a, b = max(start, 0), min(start + len(wave), n_t)
            artefact[i, :, a:b] += gains[:, None] * wave[None, a - start:b - start]
    filtered = _filter_like_epochs(artefact, sfreq)
    out = X + filtered
    return (out, artefact) if return_raw else out


def drop_channel(X, ch_names, channel, repair=False):
    """Electrode `channel` disconnected: its signal becomes flat (zeros).

    repair=True: replace it by the mean of its neighbours (what an online
    system can do as soon as it detects a flat channel).
    """
    X = np.array(X, dtype=np.float64, copy=True)
    ch_names = list(ch_names)
    i = ch_names.index(channel)
    if repair:
        neigh = [ch_names.index(c) for c in NEIGHBOURS.get(channel, [])
                 if c in ch_names]
        if not neigh:
            raise ValueError(f"no neighbour of {channel} in {ch_names}")
        X[:, i] = X[:, neigh].mean(axis=1)
    else:
        X[:, i] = 0.0
    return X


def perturbations(ch_names, noise_db=None, blink_uv=None, channels=None):
    """List of (family, level, label, function(X_test, X_train) -> X_test').

    The default levels come from config (S7). Each function gets the
    training trials too, so the noise level is defined from the training
    signal power (identical across folds).
    """
    noise_db = config.T10_NOISE_SNR_DB if noise_db is None else noise_db
    blink_uv = config.T10_BLINK_UV if blink_uv is None else blink_uv
    channels = config.T10_DROP_CHANNELS if channels is None else channels
    out = [("propre", "", "propre", lambda Xt, Xtr: Xt)]
    for db in noise_db:
        out.append(("bruit", f"{db} dB", f"bruit {db} dB",
                    lambda Xt, Xtr, db=db: add_noise(
                        Xt, db, reference_power=signal_power(Xtr))))
    for uv in sorted(set(blink_uv) | {config.T10_BLINK_NOMINAL_UV}):
        out.append(("clignement", f"{uv} µV", f"clignements {uv} µV",
                    lambda Xt, Xtr, uv=uv: add_blinks(Xt, ch_names, uv)))
    for ch in channels:
        if ch not in ch_names:
            continue
        out.append(("canal", ch, f"canal {ch} perdu",
                    lambda Xt, Xtr, ch=ch: drop_channel(Xt, ch_names, ch)))
        if NEIGHBOURS.get(ch) and any(c in ch_names for c in NEIGHBOURS[ch]):
            out.append(("canal_repare", ch, f"canal {ch} perdu + réparé",
                        lambda Xt, Xtr, ch=ch: drop_channel(Xt, ch_names, ch,
                                                            repair=True)))
    return out


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def robustness_subject(model, X, y, ch_names, perturbs=None,
                       n_splits=config.N_FOLDS, seed=config.RANDOM_SEED):
    """Intra-subject k-fold: fit on CLEAN training trials, score every
    perturbation on the same test trials.

    Returns {label: (family, level, mean accuracy over folds)}.
    """
    from sklearn.metrics import accuracy_score

    X = np.asarray(X, dtype=np.float64)
    perturbs = perturbs or perturbations(ch_names)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    accs = {label: [] for _, _, label, _ in perturbs}
    for train, test in cv.split(X, y):
        m = clone(model).fit(X[train], y[train])
        for _, _, label, fn in perturbs:
            accs[label].append(accuracy_score(y[test], m.predict(fn(X[test], X[train]))))
    return {label: (fam, lvl, float(np.mean(accs[label])))
            for fam, lvl, label, _ in perturbs}


def nominal_labels(ch_names):
    """The perturbations used for the T10 verdict (one per family)."""
    labels = [f"bruit {config.T10_NOISE_NOMINAL_DB} dB",
              f"clignements {config.T10_BLINK_NOMINAL_UV} µV"]
    labels += [f"canal {c} perdu" for c in config.T10_DROP_CHANNELS if c in ch_names]
    return labels
