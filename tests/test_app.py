"""Smoke test: the Streamlit app runs in both modes without exceptions."""
from pathlib import Path

import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.mark.parametrize("mode", ["Illustrative Mode", "Literature-Calibrated Research Mode"])
def test_app_runs(mode):
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    at.radio[0].set_value(mode).run()
    assert not at.exception, [e.value for e in at.exception]


def test_illustrative_defaults_unchanged():
    at = AppTest.from_file(APP, default_timeout=180)
    at.run()
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Current-election preference"] == "Established Voters"
    assert metrics["Long-run participation preference"] == "Young / First-Time Voters"
    assert metrics["Intertemporal reversal (λ=0 vs λ=1)"] == "Yes"


def test_query_params_seed_scenario_and_round_trip():
    at = AppTest.from_file(APP, default_timeout=180)
    at.query_params["mode"] = "research"
    at.query_params["beta"] = "0.9"
    at.query_params["T"] = "6"
    at.query_params["lam"] = "0.3"
    at.query_params["delta"] = "0.2"
    at.query_params["seed"] = "7"
    at.query_params["ys"] = "not-a-number"
    at.run()
    assert not at.exception
    assert at.radio[0].value == "Literature-Calibrated Research Mode"
    sliders = {s.label: s.value for s in at.sidebar.slider}
    assert sliders["β — discount factor"] == pytest.approx(0.9)
    assert sliders["T — future elections"] == 6
    assert sliders["λ — organizational internalization"] == pytest.approx(0.3)
    assert sliders["Δ — youth persistence premium (SCENARIO VARIABLE)"] == pytest.approx(0.2)
    assert sliders["Youth-profile support probability (%)"] == pytest.approx(55.0)
    qp = at.query_params
    assert qp["mode"] == ["research"] or qp["mode"] == "research"
    seed_val = qp["seed"]
    assert (seed_val[0] if isinstance(seed_val, list) else seed_val) == "7"


def test_delta_survives_mode_switch():
    at = AppTest.from_file(APP, default_timeout=180)
    at.query_params["mode"] = "research"
    at.query_params["delta"] = "0.25"
    at.run()
    at.radio[0].set_value("Illustrative Mode").run()
    at.radio[0].set_value("Literature-Calibrated Research Mode").run()
    assert not at.exception
    sliders = {s.label: s.value for s in at.sidebar.slider}
    assert sliders["Δ — youth persistence premium (SCENARIO VARIABLE)"] == pytest.approx(0.25)
