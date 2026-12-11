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
