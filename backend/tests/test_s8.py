"""S8 tests - window steps ("du signal au mouvement"), test report, EEGNet."""

import argparse
import json

import numpy as np
import pandas as pd
import pytest

from handmind import config
from handmind.online.classifier import OnlineClassifier
from handmind.online.steps import StepsTracker, band_power
from scripts.export_steps import pick, plot_steps, replay_steps
from tests.test_online import SFREQ, _synthetic_recording, _train_bundle


@pytest.fixture(scope="module")
def bundle():
    return _train_bundle()


# ---------------------------------------------------------------------------
# Steps of one window
# ---------------------------------------------------------------------------
def test_band_power_of_a_sine():
    t = np.arange(160) / SFREQ
    x = 10e-6 * np.sin(2 * np.pi * 10 * t)          # 10 µV peak at 10 Hz
    mu = band_power(x, SFREQ, (8, 12))[0]
    beta = band_power(x, SFREQ, (13, 30))[0]
    assert mu > 20 * beta
    # Parseval: power of a sine = A²/2 -> 5e-11 V² (Hann window, ±30 %)
    assert 0.7 * 5e-11 < mu < 1.3 * 5e-11


def test_steps_message_structure(bundle):
    data, markers = _synthetic_recording(seconds=20)
    pairs = replay_steps(bundle, data, SFREQ, config.CHANNELS_ALL, markers)
    m, e = pairs[-1]
    assert e["type"] == "etapes" and e["numero"] == m["numero"] and e["t"] == m["t"]
    assert e["canaux"] == ["C3", "Cz", "C4"]
    win = int(config.ONLINE_WINDOW_S * SFREQ)
    assert np.array(e["brut"]).shape == (3, win) == np.array(e["filtre"]).shape
    assert set(e["probas"]) == set(bundle["classes"])
    assert abs(sum(e["probas"].values()) - 1) < 0.01
    assert e["classe"] == m["classe"] and e["confiance"] == m["confiance"]
    assert len(e["votes"]) == config.ONLINE_N_VOTE
    for c in e["canaux"]:
        assert set(e["puissance"][c]) == {"mu", "beta", "mu_variation_pct",
                                          "beta_variation_pct"}
    json.dumps(e)                       # JSON-serialisable for the WebSocket


def test_steps_raw_is_unfiltered_and_in_microvolts(bundle):
    data, markers = _synthetic_recording(seconds=10)
    data[config.CHANNELS_ALL.index("C3")] += 50e-6     # DC offset: raw only
    _, e = replay_steps(bundle, data, SFREQ, config.CHANNELS_ALL, markers)[-1]
    assert np.mean(e["brut"][0]) > 40                  # 50 µV offset kept
    assert abs(np.mean(e["filtre"][0])) < 5            # removed by the band-pass


def test_steps_show_desynchronisation():
    """Power drops on C3 -> negative mu variation on C3, not on C4."""
    tr = StepsTracker(config.CHANNEL_CONFIGS["B"], SFREQ)
    t = np.arange(160) / SFREQ
    rng = np.random.default_rng(0)
    from handmind.online.decision import DecisionMaker
    dm = DecisionMaker(["repos", "main_gauche", "main_droite"])
    dm.update([1, 0, 0])
    i3, i4 = config.CHANNEL_CONFIGS["B"].index("C3"), config.CHANNEL_CONFIGS["B"].index("C4")
    for k in range(60):                                 # 15 s of "rest"
        x = rng.normal(0, 1e-6, (17, 160))
        x[[i3, i4]] += 10e-6 * np.sin(2 * np.pi * 10 * t + k)
        e = tr(x, x, [1, 0, 0], dm, k, k, ("repos", 1.0))
    x = rng.normal(0, 1e-6, (17, 160))
    x[i3] += 3e-6 * np.sin(2 * np.pi * 10 * t)          # ERD on C3
    x[i4] += 10e-6 * np.sin(2 * np.pi * 10 * t)
    e = tr(x, x, [0, 0, 1], dm, 99, 99, ("main_droite", 0.9))
    assert e["puissance"]["C3"]["mu_variation_pct"] < -50
    assert abs(e["puissance"]["C4"]["mu_variation_pct"]) < 20


def test_steps_off_by_default_and_outside_t12(bundle):
    clf = OnlineClassifier(bundle, config.CHANNELS_ALL, SFREQ)
    data, _ = _synthetic_recording(seconds=5)
    clf.push(data.T, np.arange(data.shape[1]) / SFREQ)
    assert clf.pop_steps() == [] and clf.last_steps is None


def test_steps_for_config_without_c3():
    tr = StepsTracker(["FC3", "FC4", "CP1", "CP2"], SFREQ)
    assert tr.channels == ["FC3", "FC4", "CP1"]        # falls back to 3 channels


def test_pick_and_plot(bundle, tmp_path):
    data, markers = _synthetic_recording(seconds=40)
    pairs = replay_steps(bundle, data, SFREQ, config.CHANNELS_ALL, markers)
    m, e = pick(pairs)
    assert m["classe"] != "repos" and m["classe"] == m["vraie_classe"]
    m2, _ = pick(pairs, t=10.0)
    assert abs(m2["t"] - 10.0) <= config.ONLINE_STEP_S
    plot_steps(m, e, tmp_path / "f.png")
    assert (tmp_path / "f.png").stat().st_size > 10_000


def test_bridge_sends_steps_before_prediction(bundle):
    """Seance.tour() with --etapes: one etapes message before each decision."""
    from handmind.server.pont_classifieur import Seance, lire_arguments

    data, markers = _synthetic_recording(seconds=6)

    class FakeSource:
        ch_names, sfreq, scale = config.CHANNELS_ALL, SFREQ, 1.0

        def __init__(self):
            self.sent = False

        def to_unix(self, ts):
            return 1.8e9 + ts

        def pull(self, timeout=0.0):
            if self.sent:
                return np.zeros((0, 64)), np.zeros(0), []
            self.sent = True
            return data.T, np.arange(data.shape[1]) / SFREQ, markers

    for flag, expect in (([], 0), (["--etapes"], 1)):
        s = Seance(FakeSource(), bundle, lire_arguments(flag + ["--silencieux"]))
        out = s.tour()
        preds = [x for x in out if "type" not in x]
        steps = [x for x in out if x.get("type") == "etapes"]
        assert len(preds) > 10 and len(steps) == expect * len(preds)
        if expect:
            assert out[0]["type"] == "etapes" and out[1]["numero"] == out[0]["numero"]


# ---------------------------------------------------------------------------
# Test report (T1-T16)
# ---------------------------------------------------------------------------
@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    import handmind.test_plan as tp
    r, docs = tmp_path / "results", tmp_path / "docs"
    r.mkdir()
    docs.mkdir()
    monkeypatch.setattr(tp, "R", r)
    monkeypatch.setattr(tp, "DOCS", docs)
    return r, docs


def test_report_all_todo_without_files(results_dir):
    from handmind.test_plan import TODO, collect
    rows = collect()
    assert [r["id"] for r in rows] == [f"T{i}" for i in range(1, 17)]
    assert all(r["verdict"] == TODO for r in rows)


def test_report_reads_result_files(results_dir):
    from handmind.test_plan import FAIL, OK, collect
    r, docs = results_dir
    pd.DataFrame({"subject": [1, 2] * 2, "model": ["riemann"] * 4,
                  "config": ["B", "B", "C", "C"], "acc_mean": [0.8, 0.7, 0.6, 0.6],
                  "kappa_mean": [0.6, 0.4, 0.2, 0.2]}).to_csv(r / "s3_baselines.csv")
    pd.DataFrame({"subject": [1, 1, 2, 2], "method": ["sans_calibration",
                  config.T9_PRIMARY_METHOD] * 2, "acc": [0.6, 0.7, 0.62, 0.7],
                  "repeat": 0, "n_calib": 20}).to_csv(r / "s7_t9_2classes.csv")
    (r / "s6_t12.md").write_text("| 2.5 ms | 6.0 ms | 146.3 ms | x | OK |",
                                 encoding="utf-8")
    # cp1252 on purpose: what Python writes by default on a French Windows
    (docs / "resultats_T14.txt").write_text("T14 : 100 reçus -> RÉUSSI\n",
                                            encoding="cp1252")
    (docs / "resultats_T16.txt").write_text("VERDICT : ECHEC\n", encoding="utf-8")
    rows = {x["id"]: x for x in collect({"T2": (5, 0, 0), "T3": (1, 1, 0)})}
    assert rows["T2"]["verdict"] == OK and rows["T3"]["verdict"] == FAIL
    assert rows["T5"]["verdict"] == OK and "75.0%" in rows["T5"]["mesure"]
    assert rows["T6"]["verdict"] == FAIL                 # kappa 0.2 < 0.25
    assert rows["T9"]["verdict"] == OK and "+9.0 pts" in rows["T9"]["mesure"]
    assert rows["T12"]["verdict"] == OK
    assert rows["T14"]["verdict"] == OK and rows["T16"]["verdict"] == FAIL


def test_report_markdown():
    from handmind.test_plan import collect
    from scripts.test_report import to_markdown
    md = to_markdown(collect({"T1": (0, 0, 1)}), "10 passed")
    assert md.count("\n| T") == 16 and "Bilan" in md


# ---------------------------------------------------------------------------
# EEGNet (optional)
# ---------------------------------------------------------------------------
def test_eegnet_is_optional_not_default():
    from handmind.models import ALL_MODELS, MODELS
    assert "eegnet" in ALL_MODELS and "eegnet" not in MODELS


def test_eegnet_learns_a_rhythm():
    pytest.importorskip("torch")
    from handmind.eegnet import EEGNetClassifier
    from handmind.models import make_model
    rng = np.random.default_rng(0)
    n, T = 60, 160
    t = np.arange(T) / SFREQ
    y = np.array([1, 2] * (n // 2))
    X = rng.normal(0, 10e-6, (n, 6, T))
    for i in range(n):
        X[i, 0 if y[i] == 1 else 5] += 15e-6 * np.sin(2 * np.pi * 11 * t + rng.uniform(0, 6))
    m = make_model("eegnet", 6)
    assert isinstance(m, EEGNetClassifier)
    m.set_params(epochs=80).fit(X[:40], y[:40])
    P = m.predict_proba(X[40:])
    assert P.shape == (20, 2) and np.allclose(P.sum(1), 1, atol=1e-5)
    assert list(m.classes_) == [1, 2]
    assert np.mean(m.predict(X[40:]) == y[40:]) >= 0.8
