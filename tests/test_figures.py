"""scripts/make_figures.py writes all four figures."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_make_figures(tmp_path):
    spec = importlib.util.spec_from_file_location("make_figures", ROOT / "scripts" / "make_figures.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--n", "500", "--sweep-n", "300", "--out", str(tmp_path)])
    names = {p.name for p in tmp_path.glob("*.png")}
    assert names == {
        "lambda_star_histogram.png",
        "p_youth_preferred_vs_lambda.png",
        "rho_lambda_region_map.png",
        "reversal_rate_vs_delta.png",
    }
