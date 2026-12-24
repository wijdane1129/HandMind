"""S9 tests - final evaluation on the demo subjects (synthetic subjects)."""

import numpy as np
import pandas as pd

from handmind import config
from scripts import final_eval
from tests.test_s7 import _subjects


def _datasets():
    ds = _subjects(6, n_trials=40)
    return ds[:4], ds[4:]          # train, demo


def test_inter_never_trains_on_demo():
    train, demo = _datasets()
    rows = final_eval.run_inter(train, demo, ["riemann"], balance=False)
    assert [r["subject"] for r in rows] == [5, 6]
    assert all(r["n_trials"] == 40 for r in rows)    # all demo trials tested


def test_calibrated_tests_on_other_trials():
    train, demo = _datasets()
    rows = final_eval.run_calibrated(train, demo, balance=False, n_repeats=2)
    assert all(r["n_trials"] == 40 - config.N_CALIB_TRIALS for r in rows)
    assert all(0 <= r["acc"] <= 1 for r in rows)


def test_intra_rows():
    _, demo = _datasets()
    rows = final_eval.run_intra(demo, ["riemann", "csp_lda"], balance=False)
    assert len(rows) == 4 and {r["model"] for r in rows} == {"riemann", "csp_lda"}


def test_report_and_figures(tmp_path, monkeypatch):
    train, demo = _datasets()
    frames = []
    for prot, rows in (("intra", final_eval.run_intra(demo, ["riemann"], False)),
                       ("inter", final_eval.run_inter(train, demo, ["riemann"], False)),
                       ("calibre", final_eval.run_calibrated(train, demo, False,
                                                             n_repeats=1))):
        frames.append(pd.DataFrame(rows).assign(protocol=prot, config="B", n_classes=2))
    df = pd.concat(frames, ignore_index=True)
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)   # no online CSV here
    md = final_eval.to_markdown({2: df}, n_demo=2, n_train=4)
    assert "2 sujets de démonstration" in md and "| calibre | B | riemann |" in md
    assert "| S005 |" in md
    for fn in (final_eval.plot_by_config, final_eval.plot_by_model,
               final_eval.plot_by_subject):
        path = tmp_path / f"{fn.__name__}.png"
        fn(df, 2, path)
        assert path.stat().st_size > 5_000


def test_online_scores_read_when_present(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    pd.DataFrame({"subject": [9], "n_classes": [3], "online_decision_bal": [0.4]}).to_csv(
        tmp_path / "s9_t15.csv", index=False)
    pd.DataFrame({"subject": [9], "calibre_online_decision_bal": [0.5]}).to_csv(
        tmp_path / "s7_calibration_en_ligne_3c.csv", index=False)
    on = final_eval.online_scores(3)
    assert on["en ligne (sans calibration)"][9] == 0.4
    assert on["en ligne (calibré)"][9] == 0.5
    assert np.isclose(sum(s.iloc[0] for s in on.values()), 0.9)


def test_online_scores_ignore_another_class_count(tmp_path, monkeypatch):
    # s9_t15.csv comes from the 3-class model: not comparable with 2 classes
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    pd.DataFrame({"subject": [9], "n_classes": [3], "online_decision_bal": [0.4]}).to_csv(
        tmp_path / "s9_t15.csv", index=False)
    assert final_eval.online_scores(2) == {}
