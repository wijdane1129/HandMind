"""S7 - Test T9 (part 2): short calibration of a new subject.

In S4 (LOSO) a model trained on other people scored ~58 % in 2 classes on a
new person. Here the new person gives a few labelled trials first (20, the
cahier's number, ~2 minutes of recording) and we measure the gain.

Methods compared, all built on the Riemann pipeline chosen in S4:

    sans_calibration   model of the other subjects, used as is (S4 LOSO)
    calibration_seule  model trained ONLY on the 20 trials of the new subject
    pooled             other subjects + the 20 trials (weighted), retrained
    recentrage         re-centring (no label needed): each subject's
                       covariance matrices are "moved" so that their mean is
                       the identity; the new subject's mean comes from its
                       20 calibration trials (labels unused)
    recentrage_pooled  re-centring + the 20 labelled trials added (weighted)
                       -> primary method (config.T9_PRIMARY_METHOD), fixed
                       before looking at the results

Why re-centring works: the brain, skull and electrode placement differ from
one person to another, which shifts ALL covariance matrices of a person in
the same direction. Removing each person's mean removes that shift, the
left/right difference stays (Zanini et al., 2018, "Transfer learning: a
Riemannian geometry framework with applications to BCI", IEEE TBME).

The fitted model is a normal sklearn classifier (predict_proba, classes_),
so a calibrated model can be saved in an online bundle and used by
OnlineClassifier / pont_classifieur without any change.
"""

import numpy as np
from joblib import Parallel, delayed
from pyriemann.estimation import Covariances
from pyriemann.tangentspace import TangentSpace
try:                                    # pyriemann >= 0.10
    from pyriemann.geometry.base import invsqrtm
    from pyriemann.geometry.mean import mean_riemann
except ImportError:                     # older pyriemann
    from pyriemann.utils.base import invsqrtm
    from pyriemann.utils.mean import mean_riemann
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score

from . import config
from .models import fill_dead_channels, make_model

METHODS = ["sans_calibration", "calibration_seule", "pooled",
           "recentrage", "recentrage_pooled"]


# ---------------------------------------------------------------------------
# Re-centring
# ---------------------------------------------------------------------------
def covariances(X):
    """Same covariance estimator as the Riemann model of S3 (OAS shrinkage).
    Square matrices are already covariances: returned as they are."""
    X = np.asarray(X, dtype=np.float64)
    if X.shape[1] == X.shape[2]:
        return X
    return Covariances(estimator="oas").fit_transform(X)


def reference(C):
    """Riemannian mean of a set of covariance matrices (the 'centre')."""
    return mean_riemann(C) if len(C) > 1 else C[0]


def recenter(C, R):
    """Move the matrices so that R becomes the identity: R^-1/2 C R^-1/2."""
    W = invsqrtm(R)
    return W @ C @ W


class RecenteredRiemann(BaseEstimator, ClassifierMixin):
    """Covariances -> re-centring -> tangent space -> logistic regression.

    fit(X, y, groups=..., sample_weight=...): `groups` says which subject each
    trial comes from; every subject is re-centred with its own mean.
    The reference used at prediction time (`ref_`) is the mean of the group
    named `target` (the new subject), or set later with set_target(X).
    """

    def __init__(self, target=None, C=1.0):
        self.target = target
        self.C = C

    def fit(self, X, y, groups=None, sample_weight=None):
        C = covariances(X)
        groups = np.zeros(len(y), dtype=int) if groups is None else np.asarray(groups)
        refs = {g: reference(C[groups == g]) for g in np.unique(groups)}
        Z = np.empty_like(C)
        for g, R in refs.items():
            Z[groups == g] = recenter(C[groups == g], R)
        self.ts_ = TangentSpace(metric="riemann").fit(Z)
        self.clf_ = LogisticRegression(max_iter=1000, C=self.C)
        self.clf_.fit(self.ts_.transform(Z), y, sample_weight=sample_weight)
        self.classes_ = self.clf_.classes_
        target = self.target if self.target in refs else list(refs)[-1]
        self.ref_ = refs[target]
        return self

    def set_target(self, X):
        """Re-centre future predictions on the mean of these (unlabelled) trials."""
        self.ref_ = reference(covariances(X))
        return self

    def _features(self, X):
        C = fill_dead_channels(covariances(X), self.ref_)
        return self.ts_.transform(recenter(C, self.ref_))

    def predict_proba(self, X):
        return self.clf_.predict_proba(self._features(X))

    def predict(self, X):
        return self.clf_.predict(self._features(X))


# ---------------------------------------------------------------------------
# Calibration trials
# ---------------------------------------------------------------------------
def calib_split(y, n_calib=config.N_CALIB_TRIALS, seed=config.RANDOM_SEED):
    """Pick n_calib trials, the same number per class (10 + 10 for 2 classes).

    Returns (calib_idx, test_idx). The test trials are all the others: they
    are NEVER used to fit or to re-centre.
    """
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    per_class = n_calib // len(classes)
    if per_class < 1:
        raise ValueError(f"{n_calib} calibration trials < {len(classes)} classes")
    calib = np.concatenate([
        rng.choice(np.flatnonzero(y == c), size=per_class, replace=False)
        for c in classes])
    calib.sort()
    test = np.setdiff1d(np.arange(len(y)), calib)
    return calib, test


def first_trials(y, n_calib=config.N_CALIB_TRIALS):
    """Online variant: the FIRST trials in time, as many per class as possible.

    In a real session the calibration is recorded before playing, so the
    calibration trials are the first ones. Returns the index of the last
    trial needed to have n_calib // n_classes trials of each class.
    """
    classes = np.unique(y)
    per_class = n_calib // len(classes)
    seen = {c: 0 for c in classes}
    for i, c in enumerate(y):
        seen[c] += 1
        if all(v >= per_class for v in seen.values()):
            return i
    raise ValueError("not enough trials for the calibration")


def calib_weight(n_source, n_calib, share=config.CALIB_SOURCE_SHARE):
    """Weight of one calibration trial: the n_calib trials together weigh
    `share` x all the source trials together."""
    return share * n_source / max(n_calib, 1)


# ---------------------------------------------------------------------------
# One method = one fitted model
# ---------------------------------------------------------------------------
def fit_method(method, sources, X_cal, y_cal):
    """Fit one calibration method.

    sources : list of (X, y) of the OTHER subjects (never the new one).
    X_cal, y_cal : the calibration trials of the new subject.
    X can be epochs, or covariance matrices computed once (much faster).
    """
    n_ch = X_cal.shape[1]
    riemann = make_model("riemann", n_ch)
    if X_cal.shape[1] == X_cal.shape[2]:
        riemann = riemann[1:]              # skip the covariance step
    Xs = np.concatenate([X for X, _ in sources]) if sources else None
    ys = np.concatenate([y for _, y in sources]) if sources else None
    w = calib_weight(len(ys), len(y_cal)) if sources else 1.0

    if method == "sans_calibration":
        return riemann.fit(np.asarray(Xs, dtype=np.float64), ys)
    if method == "calibration_seule":
        return riemann.fit(np.asarray(X_cal, dtype=np.float64), y_cal)
    if method == "pooled":
        X = np.concatenate([Xs, X_cal]).astype(np.float64)
        y = np.concatenate([ys, y_cal])
        sw = np.r_[np.ones(len(ys)), np.full(len(y_cal), w)]
        return riemann.fit(
            X, y, logisticregression__sample_weight=sw)

    groups = np.concatenate([np.full(len(y), i) for i, (_, y) in enumerate(sources)])
    target = len(sources)          # group id of the new subject
    if method == "recentrage":
        # labels of the new subject are NOT used: only its mean
        model = RecenteredRiemann().fit(Xs, ys, groups=groups)
        return model.set_target(X_cal)
    if method == "recentrage_pooled":
        X = np.concatenate([Xs, X_cal])
        y = np.concatenate([ys, y_cal])
        g = np.r_[groups, np.full(len(y_cal), target)]
        sw = np.r_[np.ones(len(ys)), np.full(len(y_cal), w)]
        return RecenteredRiemann(target=target).fit(X, y, groups=g, sample_weight=sw)
    raise ValueError(f"unknown method {method!r}, expected one of {METHODS}")


# ---------------------------------------------------------------------------
# Evaluation (T9 part 2)
# ---------------------------------------------------------------------------
def evaluate_calibration(datasets, methods=METHODS, n_calib=config.N_CALIB_TRIALS,
                         n_repeats=config.N_CALIB_REPEATS, balance=False,
                         n_jobs=1):
    """Leave-one-subject-out + short calibration.

    For each subject (the "new person"): the others are the sources; n_calib
    of its trials are drawn (n_repeats random draws), every method is scored
    on the SAME remaining trials. sans_calibration is scored on those same
    trials too, so the gain is a fair difference.

    Returns a list of rows {subject, repeat, method, acc, kappa, n_test}.
    """
    from .evaluation import balance_classes

    data = []
    for d in datasets:
        X, y = (balance_classes(d["X"], d["y"]) if balance else (d["X"], d["y"]))
        data.append((d["subject"], covariances(X), y))

    def one_subject(i):
        subject, X, y = data[i]
        rows = []
        sources = [(Xo, yo) for j, (_, Xo, yo) in enumerate(data) if j != i]
        fixed = {}   # these two models do not use the labels of the draw: fit once
        for r in range(n_repeats):
            cal, test = calib_split(y, n_calib, seed=config.RANDOM_SEED + r)
            for method in methods:
                if method in ("sans_calibration", "recentrage"):
                    if method not in fixed:
                        fixed[method] = fit_method(method, sources, X[cal], y[cal])
                    model = fixed[method]
                    if method == "recentrage":
                        model.set_target(X[cal])
                else:
                    model = fit_method(method, sources, X[cal], y[cal])
                pred = model.predict(X[test])
                rows.append({
                    "subject": subject, "repeat": r, "method": method,
                    "acc": accuracy_score(y[test], pred),
                    "kappa": cohen_kappa_score(y[test], pred),
                    "n_test": len(test), "n_calib": len(cal),
                })
        return rows

    per_subject = Parallel(n_jobs=n_jobs)(
        delayed(one_subject)(i) for i in range(len(data)))
    return [r for rows in per_subject for r in rows]
