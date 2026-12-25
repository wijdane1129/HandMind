"""Adaptive online classifier: learns the new person's "centre" while it runs.

The S5 online model scored ~42 % (balanced, 3 classes) on new people. Each
brain shifts all its covariance matrices in one direction; S7 showed that
re-centring removes that shift. Here the re-centring needs no calibration
session and no label: the person's mean is updated with every window received
(only the past is used, so it works live).

Two of these models run side by side, one per rhythm (mu 8-13 Hz and beta
13-30 Hz), and their scores are added (AdaptiveBands). An optional short
labelled recording (~2 min) then teaches the person's own patterns (calibrate).

    window -> covariance -> update of the person's mean -> re-centring
           -> tangent space -> logistic regression (trained on other people)

References: Zanini et al. 2018 (re-centring), Barachant & Congedo 2014
(incremental Riemannian mean).
"""

import copy

import numpy as np
from scipy.special import softmax
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from . import config
from .calibration import covariances, reference
from .models import fill_dead_channels
from .online.filters import StreamFilter


def _spd(M, f):
    """Apply f to the eigenvalues of symmetric matrices."""
    w, V = np.linalg.eigh(M)
    return (V * f(np.maximum(w, 1e-300))[..., None, :]) @ np.swapaxes(V, -1, -2)


def tangent(C, ref):
    """Vectors of the matrices re-centred on `ref` (float32: 64 electrodes
    give 2080 numbers per window)."""
    W = _spd(ref, lambda w: 1 / np.sqrt(w))
    L = _spd(W @ C @ W, np.log)
    i, j = np.triu_indices(L.shape[-1])
    return (L[:, i, j] * np.where(i == j, 1.0, np.sqrt(2))).astype(np.float32)


def person_features(C_trials, C_all):
    """Training features of one person: trials re-centred on the mean of the
    whole recording (what the live centre converges to). Returns (F, centre)."""
    ref = reference(np.asarray(C_all, dtype=np.float64))
    return tangent(np.asarray(C_trials, dtype=np.float64), ref), ref


class AdaptiveRiemann(BaseEstimator, ClassifierMixin):
    """predict_proba() uses the current centre; adapt() moves it.

    One person = one start_session(): the centre starts at the average of the
    training people and is replaced by the new person's own mean.
    """

    def __init__(self, C=1e-4):
        self.C = C

    def fit(self, people):
        """people: list of (F, centre, y), see person_features()."""
        F = np.concatenate([p[0] for p in people])
        refs = [p[1] for p in people]
        y = np.concatenate([p[2] for p in people])
        self.scale_ = float(F.std())
        F = F / self.scale_
        self.clf_ = LogisticRegression(C=self.C, max_iter=500,
                                       class_weight="balanced").fit(F, y)
        self.classes_ = self.clf_.classes_
        self.coef_ = self.clf_.coef_.T
        self.n_prior_ = 1
        self.prior_ = reference(np.stack(refs))
        return self.start_session()

    def start_session(self):
        self.ref_, self.n_ = self.prior_, self.n_prior_
        return self

    def center_on(self, X):
        """Offline: centre = mean of all these windows."""
        self.ref_ = reference(covariances(X))
        return self

    def session(self):
        """Independent copy for one stream (the trained part is shared)."""
        return copy.copy(self).start_session()

    def adapt(self, X):
        """Move the centre with these windows, in time order. No label."""
        for C in fill_dead_channels(covariances(X), self.ref_):
            self.n_ += 1
            S = _spd(self.ref_, np.sqrt)
            W = _spd(self.ref_, lambda w: 1 / np.sqrt(w))
            self.ref_ = S @ _spd(W @ C @ W, lambda w: w ** (1 / self.n_)) @ S
        return self

    def features(self, X):
        C = fill_dead_channels(covariances(X), self.ref_)
        return tangent(C, self.ref_) / self.scale_

    def scores(self, X):
        F = self.features(X)
        return F @ self.coef_ + self.clf_.intercept_

    def calibrate(self, X, y):
        """Learn the person's own patterns from a few labelled windows.

        Same logistic regression, but the weights are pulled towards those of
        the other people, so a few trials cannot overfit. The intercept is not
        touched: letting it move made new people worse (-4 points)."""
        F, onehot = self.features(X), np.asarray(y)[:, None] == self.classes_
        base = F @ self.clf_.coef_.T + self.clf_.intercept_
        n, dim = F.shape
        weight = (onehot / np.maximum(onehot.sum(0), 1)).sum(1)
        weight /= weight.mean()
        K = F @ F.T / dim
        lam = config.ADAPTIVE_CALIB_PENALTY / n
        step = 1 / (np.linalg.eigvalsh(K)[-1] / (2 * n) * weight.max() + lam)
        A = np.zeros(onehot.shape)
        for _ in range(500):
            error = softmax(base + K @ A, axis=1) - onehot
            A -= step * (error * weight[:, None] / n + lam * A)
        self.coef_ = self.clf_.coef_.T + F.T @ A / dim
        # the next session of this person starts from this centre
        self.prior_, self.n_prior_ = self.ref_, self.n_
        return self

    def predict_proba(self, X):
        return softmax(self.scores(X), axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class AdaptiveBands:
    """One AdaptiveRiemann per frequency band; their scores are added.

    X: (n_windows, n_bands x n_channels, n_times), the bands stacked in the
    order of bundle["bands"] (see BandsFilter).
    """

    def __init__(self, models):
        self.models = list(models)
        self.classes_ = self.models[0].classes_

    def _each(self, X):
        return zip(self.models, np.split(np.asarray(X), len(self.models), axis=1))

    def session(self):
        return AdaptiveBands([m.session() for m in self.models])

    def adapt(self, X):
        for m, x in self._each(X):
            m.adapt(x)
        return self

    def center_on(self, X):
        for m, x in self._each(X):
            m.center_on(x)
        return self

    def calibrate(self, X, y):
        for m, x in self._each(X):
            m.calibrate(x, y)
        return self

    def predict_proba(self, X):
        return softmax(sum(m.scores(x) for m, x in self._each(X)), axis=1)

    def predict(self, X):
        return self.classes_[self.predict_proba(X).argmax(axis=1)]


class BandsFilter:
    """The causal StreamFilter once per band, outputs stacked."""

    def __init__(self, sfreq, n_channels, bands):
        self.filters = [StreamFilter(sfreq, n_channels, l_freq=lo, h_freq=hi)
                        for lo, hi in bands]

    def reset(self):
        for f in self.filters:
            f.reset()

    def __call__(self, chunk):
        return np.concatenate([f(chunk) for f in self.filters])
