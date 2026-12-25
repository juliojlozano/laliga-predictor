"""Checks on the real data. They take a few seconds."""
import pytest

from laliga.data import load
from laliga.evaluate import backtest
from laliga.simulate import simulate_season


def test_beats_the_baselines_on_a_season_not_used_for_tuning():
    report = backtest(load(), "2025-26")
    assert report["matches"] == 380
    for baseline in ("historical_frequencies", "uniform"):
        assert report["dixon_coles"]["log_loss"] < report[baseline]["log_loss"]
        assert report["dixon_coles"]["rps"] < report[baseline]["rps"]


def test_simulated_places_are_consistent():
    table = simulate_season(load(), "2026-27", runs=2000)["table"]
    assert len(table) == 20
    assert sum(r["title"] for r in table) == pytest.approx(1)
    assert sum(r["top4"] for r in table) == pytest.approx(4)
    assert sum(r["relegation"] for r in table) == pytest.approx(3)
