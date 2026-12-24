"""S7 tests - robustness (T10), short calibration (T9), 3 vs 5 classes.

No download: synthetic epochs / recordings.
"""

import numpy as np
import pytest

from handmind import config
from handmind.calibration import (METHODS, RecenteredRiemann, calib_split,
                                  calib_weight, evaluate_calibration,
                                  first_trials, fit_method, recenter, reference,
                                  covariances)
from handmind.models import make_model
from handmind.robustness import (NEIGHBOURS, add_blinks, add_noise, blink_gains,
                                 drop_channel, perturbations, robustness_subject,
                                 signal_power)
from scripts.choose_classes import decide
from tests.test_models import synthetic_mi

CH_B = config.CHANNEL_CONFIGS["B"]
SFREQ = config.SFREQ
LEFT, RIGHT = config.EVENT_ID["main_gauche"], config.EVENT_ID["main_droite"]


def _filtered_mi(n_trials=40, seed=0):
    """Synthetic 2-class epochs on the 17 config B channels, band-passed
    like the saved epochs (the perturbations assume filtered epochs)."""
    from handmind.preprocessing import filter_signal
    X, y = synthetic_mi(n_trials=n_trials, n_channels=len(CH_B), seed=seed)
    X = np.stack([filter_signal(x, SFREQ) for x in X.astype(np.float64)])
    return X, y


# ---------------------------------------------------------------------------
# T10 - perturbations
# ---------------------------------------------------------------------------
def test_noise_has_requested_snr():
    X, _ = _filtered_mi()
    for db in (20, 5, 0):
        noisy = add_noise(X, db)
        snr = 10 * np.log10(signal_power(X) / signal_power(noisy - X))
        assert np.allclose(snr, db, atol=0.5)


def test_perturbations_do_not_modify_input():
    X, _ = _filtered_mi(10)
    before = X.copy()
    add_noise(X, 0)
    add_blinks(X, CH_B, 200)
    drop_channel(X, CH_B, "C3")
    assert np.array_equal(X, before)


def test_blink_is_frontal_and_mostly_removed_by_filter():
    gains = blink_gains(config.CHANNELS_ALL)
    assert gains[config.CHANNELS_ALL.index("Fp1")] == 1.0
    assert gains[config.CHANNELS_ALL.index("C3")] < gains[config.CHANNELS_ALL.index("FC3")]
    assert gains[config.CHANNELS_ALL.index("FC3")] < gains[config.CHANNELS_ALL.index("AF3")]
    X = np.zeros((20, len(CH_B), 561))
    out, raw = add_blinks(X, CH_B, 150, rate_hz=1.0, return_raw=True)
    assert raw.max() > 0                       # blinks were added
    # the 8-30 Hz band-pass removes most of the slow blink energy
    assert signal_power(out).sum() < 0.2 * signal_power(raw).sum()


def test_drop_channel_flat_and_repair():
    X, _ = _filtered_mi(6)
    i = CH_B.index("C3")
    flat = drop_channel(X, CH_B, "C3")
    assert np.all(flat[:, i] == 0)
    rep = drop_channel(X, CH_B, "C3", repair=True)
    neigh = [CH_B.index(c) for c in NEIGHBOURS["C3"]]
    assert np.allclose(rep[:, i], X[:, neigh].mean(axis=1))
    with pytest.raises(ValueError):
        drop_channel(X[:, :1], ["Fp1"], "Fp1", repair=True)


def test_perturbation_list_skips_missing_channels():
    labels = [p[2] for p in perturbations(config.CHANNEL_CONFIGS["C"])]
    assert "canal C3 perdu" in labels and "propre" in labels
    # config C has no neighbour of C3 -> no "réparé" variant for C3
    assert "canal C3 perdu + réparé" not in labels


def test_robustness_clean_vs_heavy_noise():
    X, y = _filtered_mi(60)
    res = robustness_subject(make_model("riemann", len(CH_B)), X, y, CH_B)
    clean = res["propre"][2]
    assert clean > 0.85
    assert res["bruit 20 dB"][2] > clean - 0.1     # almost harmless
    assert set(res) >= {"clignements 150 µV", "canal C3 perdu"}
    # very strong noise (-20 dB = noise 100x stronger) must hurt
    strong = [p for p in perturbations(CH_B, noise_db=[-20], blink_uv=[], channels=[])]
    res2 = robustness_subject(make_model("riemann", len(CH_B)), X, y, CH_B, strong)
    assert res2["bruit -20 dB"][2] < clean - 0.15


def test_dead_electrode_brings_no_evidence():
    from handmind.models import fill_dead_channels
    X, _ = _filtered_mi(12)
    C, i = covariances(X), CH_B.index("C4")
    ref = reference(C)
    assert np.array_equal(fill_dead_channels(C, ref), C)      # live: untouched
    fixed = fill_dead_channels(covariances(drop_channel(X, CH_B, "C4")), ref)
    live = [k for k in range(len(CH_B)) if k != i]
    # same Riemannian distance to the reference as the model WITHOUT C4
    from pyriemann.utils.distance import distance_riemann
    for a in fixed:
        assert np.isclose(distance_riemann(a, ref),
                          distance_riemann(a[np.ix_(live, live)], ref[np.ix_(live, live)]))


def test_fit_method_same_result_on_epochs_and_covariances():
    ds = _subjects(4)
    src, new = [(d["X"], d["y"]) for d in ds[:3]], ds[3]
    csrc = [(covariances(X), y) for X, y in src]
    cal, test = calib_split(new["y"], 20)
    Cn = covariances(new["X"])
    for m in METHODS:
        a = fit_method(m, src, new["X"][cal], new["y"][cal]).predict_proba(new["X"][test])
        b = fit_method(m, csrc, Cn[cal], new["y"][cal]).predict_proba(Cn[test])
        assert np.allclose(a, b), m


# ---------------------------------------------------------------------------
# T9 - calibration
# ---------------------------------------------------------------------------
def _subjects(n=4, n_trials=40, shift=3.0):
    """Subjects sharing the same L/R pattern, each with its own global
    scaling of the channels (like a different skull / electrode placement):
    exactly what re-centring removes."""
    rng = np.random.default_rng(0)
    out = []
    for s in range(n):
        X, y = synthetic_mi(n_trials=n_trials, n_channels=6, seed=s)
        mix = np.eye(6) + rng.normal(0, 0.4, (6, 6))   # subject-specific mixing
        gain = np.exp(rng.normal(0, np.log(shift), 6))
        X = np.einsum("ij,njt->nit", mix * gain[:, None], X.astype(np.float64))
        out.append({"subject": s + 1, "X": X, "y": y})
    return out


def test_calib_split_balanced_and_disjoint():
    y = np.array([LEFT, RIGHT] * 25)
    cal, test = calib_split(y, 20)
    assert len(cal) == 20 and np.sum(y[cal] == LEFT) == 10
    assert not set(cal) & set(test) and len(cal) + len(test) == len(y)
    with pytest.raises(ValueError):
        calib_split(np.arange(30), 20)            # 30 classes > 20 trials


def test_first_trials_in_time_order():
    y = np.array([LEFT] * 12 + [RIGHT] * 12)
    assert first_trials(y, 20) == 12 + 10 - 1
    with pytest.raises(ValueError):
        first_trials(np.array([LEFT] * 15 + [RIGHT] * 5), 20)


def test_calib_weight():
    assert calib_weight(1000, 20, share=1.0) == 50.0


def test_recenter_makes_mean_identity():
    d = _subjects(1)[0]
    C = covariances(d["X"])
    Z = recenter(C, reference(C))
    assert np.allclose(reference(Z), np.eye(6), atol=1e-6)


def test_recentered_model_is_a_classifier():
    ds = _subjects(3)
    X = np.concatenate([d["X"] for d in ds])
    y = np.concatenate([d["y"] for d in ds])
    g = np.repeat([0, 1, 2], [len(d["y"]) for d in ds])
    m = RecenteredRiemann(target=2).fit(X, y, groups=g)
    P = m.predict_proba(ds[2]["X"])
    assert P.shape == (len(ds[2]["y"]), 2) and np.allclose(P.sum(1), 1)
    assert list(m.classes_) == [LEFT, RIGHT]


@pytest.mark.parametrize("method", METHODS)
def test_every_method_fits(method):
    ds = _subjects(3)
    sources = [(d["X"], d["y"]) for d in ds[:2]]
    cal, _ = calib_split(ds[2]["y"], 20)
    m = fit_method(method, sources, ds[2]["X"][cal], ds[2]["y"][cal])
    assert m.predict(ds[2]["X"]).shape == ds[2]["y"].shape


def test_calibration_never_tests_on_calibration_trials():
    rows = evaluate_calibration(_subjects(3), ["sans_calibration", "pooled"],
                                n_calib=20, n_repeats=2)
    assert {r["n_test"] for r in rows} == {40 - 20}
    assert len(rows) == 3 * 2 * 2


def test_recentring_helps_when_subjects_are_shifted():
    rows = evaluate_calibration(_subjects(5, shift=4.0),
                                ["sans_calibration", "recentrage_pooled"],
                                n_calib=20, n_repeats=2)
    acc = {m: np.mean([r["acc"] for r in rows if r["method"] == m])
           for m in ("sans_calibration", "recentrage_pooled")}
    assert acc["recentrage_pooled"] > acc["sans_calibration"] + 0.05


def test_calibrated_bundle_works_online():
    """A RecenteredRiemann model in a bundle runs in OnlineClassifier."""
    from handmind.online.classifier import OnlineClassifier
    from tests.test_online import _synthetic_recording
    from scripts.train import causal_windows
    from handmind.online.filters import filter_causal

    data, markers = _synthetic_recording(seconds=60, seed=1)
    picks = [config.CHANNELS_ALL.index(c) for c in CH_B]
    filt = filter_causal(data[picks], SFREQ)
    ev = np.array([[int(o * SFREQ), 0, config.EVENT_ID[m]] for o, m in markers])
    classes = ["repos", "main_gauche", "main_droite"]
    X, y = causal_windows(filt, SFREQ, ev, classes)
    model = RecenteredRiemann().fit(X, y)
    bundle = {"model": model, "ch_names": CH_B, "sfreq": SFREQ, "classes": classes,
              "model_name": "riemann_calibre", "config": "B"}
    clf = OnlineClassifier(bundle, config.CHANNELS_ALL, SFREQ)
    msgs = clf.push(data[:, :int(5 * SFREQ)].T, np.arange(int(5 * SFREQ)) / SFREQ)
    assert msgs and all(m["classe"] in classes for m in msgs)


def test_eval_online_skips_calibration_part():
    from scripts.eval_online import evaluate_recording
    from tests.test_online import _synthetic_recording, _train_bundle

    bundle = _train_bundle()
    data, markers = _synthetic_recording(seconds=60, seed=2)
    full, _ = evaluate_recording(bundle, data, SFREQ, config.CHANNELS_ALL, markers)
    late, _ = evaluate_recording(bundle, data, SFREQ, config.CHANNELS_ALL, markers,
                                 skip_before=30.0)
    assert 0 < late["n_windows_online"] < full["n_windows_online"]
    assert 0 < late["n_windows_offline"] < full["n_windows_offline"]


# ---------------------------------------------------------------------------
# 3 or 5 classes
# ---------------------------------------------------------------------------
def test_choose_classes_rule():
    assert decide(0.45, 0.35)[0] == 5
    assert decide(0.45, 0.25)[0] == 3       # online too weak
    assert decide(0.35, 0.35)[0] == 3       # T7 fails
    assert decide(None, 0.35)[0] == 3       # not measured -> safe choice
    assert config.ONLINE_CLASSES in (3, 5)


# ---------------------------------------------------------------------------
# scripts.calibrate - calibrated online model of one demo subject
# ---------------------------------------------------------------------------
def _fake_physionet(subject, seconds=150):
    """Continuous 'PhysioNet' Raw: 64 channels, cues every 4 s, 3 runs glued
    with boundary annotations, a subject-specific channel gain."""
    import mne
    from tests.test_online import _synthetic_recording
    data, markers = _synthetic_recording(seconds=seconds, seed=subject)
    gain = np.exp(np.random.default_rng(subject).normal(0, 0.4, 64))[:, None]
    info = mne.create_info(config.CHANNELS_ALL, SFREQ, ch_types="eeg")
    raw = mne.io.RawArray(data * gain, info, verbose="error")
    on, names = zip(*markers)
    ann = mne.Annotations(list(on) + [110.0, 130.0], [4.0] * len(on) + [0, 0],
                          list(names) + ["BAD boundary", "EDGE boundary"])
    raw.set_annotations(ann, emit_warning=False)
    return raw


def test_calibrate_subject_end_to_end(monkeypatch):
    import handmind.data
    from scripts import calibrate
    from scripts.train import online_windows_per_subject
    from tests.test_online import _train_bundle

    monkeypatch.setattr(handmind.data, "load_physionet_raw", _fake_physionet)
    classes = config.CLASS_SETS[3]
    sources = online_windows_per_subject([1, 2, 3], "B", classes)
    bundle, rec = calibrate.calibrate_subject(9, sources, "B", classes, n_calib=18)

    assert bundle["calibrated_subject"] == 9 and bundle["n_calib"] == 18
    assert 9 not in bundle["train_subjects"]
    # 6 trials per class, one left-hand cue every 16 s -> calibration ends
    # inside the first run (before the first boundary at 110 s)
    assert 80 < bundle["calib_end_s"] < 110 and bundle["calib_runs"] == [4]
    assert 4 not in bundle["free_runs"]
    res = calibrate.evaluate(bundle, rec, base_bundle=_train_bundle())
    assert set(res) == {"calibre", "sans_calibration"}
    assert res["calibre"]["n_windows_online"] > 0
    assert res["calibre"]["online_raw_bal"] > 0.5   # synthetic data is easy
    with pytest.raises(ValueError):
        calibrate.calibrate_subject(1, sources, "B", classes)   # a source subject
