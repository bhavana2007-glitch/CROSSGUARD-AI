"""Run with:  python -m pytest -q   (or:  python tests/test_scenarios.py)"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from main import run_simulation
from modules.occlusion_memory import summarize_durations
from modules.simulator import SCENARIOS
from modules.stopping_distance import required_distance, stopping_distance


def test_stopping_table_matches_proposal():
    for kmh, stop, req in ((20, 12.19, 19.97), (30, 21.18, 30.35), (40, 32.10, 42.65), (50, 44.94, 56.89)):
        v = kmh / 3.6
        assert abs(stopping_distance(v) - stop) < 0.06
        assert abs(required_distance(v, t_latency=0.5) - req) < 0.06


def test_memory_eligibility_arithmetic():
    assert abs(config.MEMORY_WINDOW_S * (1 - config.PED_CONF_THRESHOLD) - 4.0) < 1e-9


def test_summary():
    s = summarize_durations([1, 2, 3, 4, 10])
    assert s["median_s"] == 3 and s["n"] == 5


def test_all_scenarios():
    for name in SCENARIOS:
        r = run_simulation(name, quiet=True)
        assert r["ok"], f"{name}: peak {r['peak']}"


if __name__ == "__main__":
    for fn in (test_stopping_table_matches_proposal, test_memory_eligibility_arithmetic, test_summary, test_all_scenarios):
        fn()
        print("ok", fn.__name__)
