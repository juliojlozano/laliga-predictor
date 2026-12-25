from datetime import date, timedelta

import numpy as np
from scipy.optimize import check_grad

from laliga.data import Match
from laliga.model import Settings, _negative_log_likelihood, fit

START = date(2024, 8, 1)


def synthetic_league(strength, rounds=30, seed=1):
    """Matches drawn from known team strengths."""
    rng = np.random.default_rng(seed)
    matches = []
    day = 0
    for _ in range(rounds):
        for home in strength:
            for away in strength:
                if home == away:
                    continue
                lam = np.exp(0.1 + 0.25 + strength[home] - strength[away])
                mu = np.exp(0.1 + strength[away] - strength[home])
                matches.append(Match("x", START + timedelta(days=day // 20), home, away,
                                     int(rng.poisson(lam)), int(rng.poisson(mu))))
                day += 1
    return matches


def test_gradient_matches_finite_differences():
    rng = np.random.default_rng(0)
    n, games = 4, 60
    h = rng.integers(0, n, games)
    a = (h + 1 + rng.integers(0, n - 1, games)) % n
    x, y = rng.integers(0, 3, games).astype(float), rng.integers(0, 3, games).astype(float)
    args = (h, a, x, y, rng.random(games), np.zeros(n), 1.0)
    params = np.concatenate([rng.normal(0, 0.2, 2 * n), [0.1, 0.3, 0.05]])
    error = check_grad(lambda p: _negative_log_likelihood(p, *args)[0],
                       lambda p: _negative_log_likelihood(p, *args)[1], params)
    assert error < 1e-4


def test_recovers_the_order_of_team_strength():
    strength = {"strong": 0.4, "good": 0.15, "average": -0.1, "weak": -0.45}
    matches = synthetic_league(strength)
    model = fit(matches, date(2030, 1, 1), Settings(decay=0, shrink=0.1))
    rating = dict(zip(model.teams, model.attack + model.defence))
    assert sorted(rating, key=rating.get, reverse=True) == list(strength)
    assert 0.15 < model.home_adv < 0.35


def test_probabilities_add_up():
    model = fit(synthetic_league({"a": 0.2, "b": -0.2}), date(2030, 1, 1))
    assert np.isclose(model.score_matrix("a", "b").sum(), 1)
    assert np.isclose(sum(model.outcome("a", "b")), 1)
    assert model.outcome("a", "b")[0] > model.outcome("b", "a")[0]


def test_results_on_or_after_the_cutoff_are_ignored():
    past = synthetic_league({"a": 0.2, "b": 0.0, "c": -0.2}, rounds=5)
    cutoff = max(m.date for m in past) + timedelta(days=1)
    future = [Match("x", cutoff, "c", "a", 9, 0)] * 20
    before = fit(past, cutoff)
    after = fit(past + future, cutoff)
    assert np.allclose(before.attack, after.attack)
    assert np.allclose(before.defence, after.defence)
