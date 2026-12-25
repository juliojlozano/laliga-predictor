"""Monte Carlo of the matches still to be played."""
import numpy as np

from .data import newcomers
from .model import MAX_GOALS, fit


def simulate_season(matches, season, runs=10_000, settings=None, seed=0):
    in_season = [m for m in matches if m.season == season]
    played = [m for m in in_season if m.played]
    pending = [m for m in in_season if not m.played]
    if not played:
        raise ValueError(f"no results yet for {season}")

    last = max(m.date for m in played)
    as_of = last.fromordinal(last.toordinal() + 1)
    model = fit(matches, as_of, settings, newcomers(matches, season))

    teams = sorted({m.home for m in in_season})
    index = {t: i for i, t in enumerate(teams)}
    points = np.zeros((runs, len(teams)))
    diff = np.zeros_like(points)
    scored = np.zeros_like(points)

    def add(h, a, home_goals, away_goals):
        points[:, h] += np.where(home_goals > away_goals, 3, home_goals == away_goals)
        points[:, a] += np.where(away_goals > home_goals, 3, home_goals == away_goals)
        diff[:, h] += home_goals - away_goals
        diff[:, a] += away_goals - home_goals
        scored[:, h] += home_goals
        scored[:, a] += away_goals

    for m in played:
        add(index[m.home], index[m.away],
            np.full(runs, m.home_goals), np.full(runs, m.away_goals))

    rng = np.random.default_rng(seed)
    size = MAX_GOALS + 1
    for m in pending:
        matrix = model.score_matrix(m.home, m.away).ravel()
        draws = rng.choice(size * size, size=runs, p=matrix)
        add(index[m.home], index[m.away], draws // size, draws % size)

    # La Liga breaks ties on head-to-head first; goal difference is a simplification.
    key = points * 1e6 + (diff + 500) * 1e3 + scored + rng.random(points.shape)
    position = (-key).argsort(axis=1).argsort(axis=1) + 1

    table = [
        {
            "team": team,
            "points": float(points[:, i].mean()),
            "title": float(np.mean(position[:, i] == 1)),
            "top4": float(np.mean(position[:, i] <= 4)),
            "relegation": float(np.mean(position[:, i] > len(teams) - 3)),
        }
        for team, i in index.items()
    ]
    table.sort(key=lambda row: -row["points"])
    return {"results_up_to": last, "pending": len(pending), "table": table}
