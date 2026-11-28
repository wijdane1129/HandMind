"""S8 - The steps of ONE window, for the "du signal au mouvement" view.

Cahier, section 7: raw signal -> filtering -> window -> features ->
classification -> decision. For the window being classified, this module
gathers what Etudiant B's view displays:

    brut       last 1 s of raw signal on C3, Cz, C4 (µV)
    filtre     the same window after the causal 8-30 Hz filter (µV)
    puissance  mu (8-12 Hz) and beta (13-30 Hz) power on each displayed
               electrode, and its variation (%) compared with the recent
               average ("reference"): imagining the right hand LOWERS the mu
               power on C3 (desynchronisation, ERD) -> negative variation
    probas     probability of each class of the model
    classe_fenetre / votes / classe / confiance: threshold + vote of 3

The reference power is a moving average over ~10 s (STEPS_BASELINE_S): it
is the "usual" level of this person, the view shows how far the current
window is from it.
"""

import numpy as np

from .. import config


def band_power(x, sfreq, band):
    """Mean power (V²/Hz x Hz -> V²) of each row of x inside `band` (Hz).

    Periodogram with a Hann window: simple, enough for a 1 s display window
    (1 Hz resolution).
    """
    x = np.atleast_2d(np.asarray(x, dtype=np.float64))
    n = x.shape[1]
    w = np.hanning(n)
    spec = np.abs(np.fft.rfft(x * w, axis=1)) ** 2 / (sfreq * np.sum(w ** 2))
    f = np.fft.rfftfreq(n, 1 / sfreq)
    keep = (f >= band[0]) & (f <= band[1])
    df = f[1] - f[0]
    return 2 * spec[:, keep].sum(axis=1) * df


class StepsTracker:
    """Builds the "etapes" message of each decision and keeps the reference
    power (exponential moving average) of each displayed electrode."""

    def __init__(self, model_ch_names, sfreq, channels=config.STEPS_CHANNELS,
                 bands=config.STEPS_BANDS, step_s=config.ONLINE_STEP_S,
                 baseline_s=config.STEPS_BASELINE_S):
        self.channels = [c for c in channels if c in model_ch_names] or \
            list(model_ch_names[:3])
        self.idx = [list(model_ch_names).index(c) for c in self.channels]
        self.sfreq = float(sfreq)
        self.bands = dict(bands)
        self.alpha = min(1.0, step_s / baseline_s)
        self.reset()

    def reset(self):
        self.ref = {b: None for b in self.bands}

    def __call__(self, raw_win, filt_win, proba, decider, numero, t, decision):
        """raw_win / filt_win: (n_model_channels, n_win) in volts."""
        raw = 1e6 * np.asarray(raw_win)[self.idx]
        filt = 1e6 * np.asarray(filt_win)[self.idx]
        power = {}
        for b, band in self.bands.items():
            p = band_power(filt, self.sfreq, band)          # µV²
            if self.ref[b] is None:
                self.ref[b] = p.copy()
            var = 100 * (p - self.ref[b]) / np.maximum(self.ref[b], 1e-12)
            self.ref[b] = (1 - self.alpha) * self.ref[b] + self.alpha * p
            power[b] = (p, var)
        classes = decider.classes
        return {
            "type": "etapes",
            "numero": numero,
            "t": t,
            "canaux": self.channels,
            "fs": self.sfreq,
            "brut": [[round(float(v), 2) for v in row] for row in raw],
            "filtre": [[round(float(v), 2) for v in row] for row in filt],
            "puissance": {
                c: {**{b: round(float(power[b][0][i]), 3) for b in self.bands},
                    **{f"{b}_variation_pct": round(float(power[b][1][i]), 1)
                       for b in self.bands}}
                for i, c in enumerate(self.channels)},
            "probas": {c: round(float(p), 3) for c, p in zip(classes, proba)},
            "seuil": decider.threshold,
            "classe_fenetre": decider.labels[-1] if decider.labels else "",
            "votes": list(decider.labels),
            "classe": decision[0],
            "confiance": round(float(decision[1]), 3),
        }
