import importlib.util
from collections import Counter
from pathlib import Path

from laliga.data import load, newcomers

spec = importlib.util.spec_from_file_location(
    "update_data", Path(__file__).parents[1] / "scripts" / "update_data.py")
update_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(update_data)


def test_every_season_is_complete():
    matches = load()
    for season, count in Counter(m.season for m in matches).items():
        assert count == 380, season
        # More than 20 names would mean one club is spelled two ways.
        assert len({m.home for m in matches if m.season == season}) == 20, season


def test_three_clubs_are_promoted_each_season():
    matches = load()
    seasons = sorted({m.season for m in matches})
    for season in seasons[1:]:
        assert len(newcomers(matches, season)) == 3, season


def test_both_score_shapes_are_read():
    assert update_data.full_time({"ft": [2, 1], "ht": [1, 0]}) == [2, 1]
    assert update_data.full_time([0, 0]) == [0, 0]
    assert update_data.full_time(None) is None
