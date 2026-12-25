"""Adaptive online model (handmind/adaptive.py)."""
from types import SimpleNamespace

import joblib
import numpy as np
import pytest

from handmind import config
from handmind.adaptive import AdaptiveBands, AdaptiveRiemann, person_features, tangent
from handmind.calibration import covariances
from handmind.online.classifier import OnlineClassifier

CH, SFREQ, WIN = ["C3", "Cz", "C4"], config.SFREQ, 160


def _person(rng, mix, n=40):
    """Rest / left / right change the power of C4 / C3; `mix` = this person."""
    y = np.tile([0, 1, 2], n)
    gain = np.ones((len(y), 3, 1))
    gain[y == 1, 2] = gain[y == 2, 0] = 0.4
    return mix @ (gain * rng.normal(size=(len(y), 3, WIN))), y


@pytest.fixture(scope="module")
def model():
    rng = np.random.default_rng(0)
    people = []
    for _ in range(6):
        X, y = _person(rng, np.eye(3) + 0.2 * rng.normal(size=(3, 3)))
        C = covariances(X)
        people.append((*person_features(C, C), y))
    return AdaptiveRiemann(C=1.0).fit(people)


def test_adapts_to_a_very_different_person_without_labels(model):
    rng = np.random.default_rng(1)
    X, y = _person(rng, np.array([[3.0, 1, 0], [0, 1, 1], [1, 0, 0.3]]))
    fixed = np.mean(model.session().predict(X) == y)
    live = model.session()
    pred = np.array([live.adapt(x[None]).predict(x[None])[0] for x in X])
    assert np.mean(pred[30:] == y[30:]) > fixed + 0.15


def test_sessions_are_independent(model):
    X, _ = _person(np.random.default_rng(2), 5 * np.eye(3), n=3)
    a, b = model.session(), model.session()
    a.adapt(X)
    assert a.n_ == 1 + len(X) and b.n_ == 1
    assert np.allclose(b.ref_, model.prior_)


def test_mean_converges_and_tangent_is_centred(model):
    X, _ = _person(np.random.default_rng(3), 2 * np.eye(3), n=100)
    live = model.session().adapt(X)
    assert np.abs(tangent(covariances(X), live.ref_).mean(0)).max() < 0.1


def test_online_uses_the_bundle_window_and_only_the_past(model):
    bundle = {"model": model, "ch_names": CH, "sfreq": SFREQ, "window_s": 2.0,
              "smooth": 5, "classes": config.CLASS_SETS[3]}
    rng = np.random.default_rng(4)
    x, t = rng.normal(size=(1600, 3)), np.arange(1600) / SFREQ
    def run(x):
        clf = OnlineClassifier(bundle, CH, SFREQ)
        assert clf.win == 320
        return [m["confiance"] for i in range(0, len(x), 40)
                for m in clf.push(x[i:i + 40], t[i:i + 40])]
    full = run(x)
    x2 = x.copy()
    x2[800:] = 10 * rng.normal(size=(800, 3))
    assert run(x2)[:13] == full[:13]          # the future changes nothing
    assert model.n_ == 1                      # the saved model is never modified


def test_lost_electrode_keeps_probabilities_finite(model):
    X, _ = _person(np.random.default_rng(5), np.eye(3), n=10)
    live = model.session().adapt(X)
    X[:, 0] = 0.0
    p = live.adapt(X).predict_proba(X)
    assert np.isfinite(p).all() and np.allclose(p.sum(1), 1)


def _two_bands(model):
    return AdaptiveBands([model, model])


def test_calibration_learns_the_person_and_leaves_the_general_model_alone(model):
    rng = np.random.default_rng(6)
    # this person has left and right swapped: only labels can reveal it
    X, y = _person(rng, np.eye(3)[[2, 1, 0]] * 2.0)
    X = np.concatenate([X, X], axis=1)
    general = _two_bands(model)
    before = general.session().adapt(X[:60])
    after = general.session().adapt(X[:60]).calibrate(X[:60], y[:60])
    acc = lambda m: np.mean(m.predict(X[60:]) == y[60:])
    assert acc(after) > acc(before) + 0.2
    assert np.array_equal(model.coef_, model.clf_.coef_.T)
    # a new session keeps what was learned
    assert np.allclose(after.session().predict_proba(X[60:]), after.predict_proba(X[60:]))


def test_threshold_comes_from_the_bundle_unless_given(model):
    bundle = {"model": model, "ch_names": CH, "sfreq": SFREQ, "window_s": 2.0,
              "threshold": 0.35, "classes": config.CLASS_SETS[3]}
    assert OnlineClassifier(bundle, CH, SFREQ).decider.threshold == 0.35
    assert OnlineClassifier(bundle, CH, SFREQ, threshold=0.6).decider.threshold == 0.6


def test_two_bands_run_online(model):
    bundle = {"model": _two_bands(model), "ch_names": CH, "sfreq": SFREQ,
              "bands": config.ADAPTIVE_BANDS, "window_s": 2.0, "smooth": 3,
              "classes": config.CLASS_SETS[3]}
    clf = OnlineClassifier(bundle, CH, SFREQ)
    x = np.random.default_rng(7).normal(size=(800, 3))
    msgs = [m for i in range(0, 800, 40)
            for m in clf.push(x[i:i + 40], np.arange(i, i + 40) / SFREQ)]
    assert len(msgs) == (800 - 320) // 40 + 1
    assert not np.allclose(clf.band_buffer[:3], clf.band_buffer[3:])


def test_bridge_never_plays_the_calibration_run_with_the_calibrated_model(tmp_path, monkeypatch):
    import scripts.calibrate_adaptive as ca
    from handmind.server.pont_classifieur import modele_pour
    path = tmp_path / "c.joblib"
    joblib.dump({"calib_runs": [4], "nom": "calibre"}, path)
    monkeypatch.setattr(ca, "calib_path", lambda s: path if s == 72 else tmp_path / "non")
    general, args = {"nom": "general"}, SimpleNamespace(modele=None)
    nom = lambda s, runs: modele_pour(general, SimpleNamespace(sujet=s, runs=runs), args)["nom"]
    assert nom(72, [8, 12]) == "calibre"
    assert nom(72, [4, 8, 12]) == "general"
    assert nom(10, [8, 12]) == "general"
    assert modele_pour(general, None, args) is general
