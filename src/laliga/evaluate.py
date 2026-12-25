"""Walk-forward backtest: each week is predicted using only earlier results."""
from itertools import groupby

import numpy as np

from .data import newcomers
from .model import Settings, fit


def outcome_index(match):
    if match.home_goals > match.away_goals:
        return 0
    return 1 if match.home_goals == match.away_goals else 2


def score(probabilities, outcomes):
    p = np.clip(np.asarray(probabilities), 1e-12, 1)
    o = np.eye(3)[outcomes]
    cumulative = np.cumsum(p - o, axis=1)[:, :2]
    return {
        "log_loss": float(-np.mean(np.log(p[np.arange(len(outcomes)), outcomes]))),
        "rps": float(np.mean(np.sum(cumulative ** 2, axis=1) / 2)),
        "brier": float(np.mean(np.sum((p - o) ** 2, axis=1))),
        "accuracy": float(np.mean(p.argmax(axis=1) == outcomes)),
    }


def backtest(matches, season, settings=None):
    settings = settings or Settings()
    promoted = newcomers(matches, season)
    target = [m for m in matches if m.season == season and m.played]

    model_probs, outcomes = [], []
    for _, week in groupby(target, key=lambda m: m.date.isocalendar()[:2]):
        week = list(week)
        model = fit(matches, week[0].date, settings, promoted)
        for match in week:
            model_probs.append(model.outcome(match.home, match.away))
            outcomes.append(outcome_index(match))

    # Baselines a model has to beat to be worth anything.
    start = target[0].date
    history = [outcome_index(m) for m in matches if m.played and m.date < start]
    frequencies = np.bincount(history, minlength=3) / len(history)

    return {
        "matches": len(outcomes),
        "dixon_coles": score(model_probs, outcomes),
        "historical_frequencies": score([frequencies] * len(outcomes), outcomes),
        "uniform": score([[1 / 3] * 3] * len(outcomes), outcomes),
    }
