"""Dixon-Coles (1997) model for football scores.

Each team has an attack and a defence strength. Goals are Poisson:

    home goals ~ Poisson(exp(base + home_adv + attack[home] - defence[away]))
    away goals ~ Poisson(exp(base + attack[away] - defence[home]))

plus a small correction (rho) for 0-0, 1-0, 0-1 and 1-1, which independent
Poissons get slightly wrong.
"""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

MAX_GOALS = 10


@dataclass
class Settings:
    decay: float = 0.001     # per day, so a result loses half its weight in about two years
    shrink: float = 4.0      # L2 penalty that pulls teams towards their prior
    promoted: float = 0.3    # promoted sides start this far below average


@dataclass
class Model:
    teams: list
    attack: np.ndarray
    defence: np.ndarray
    base: float
    home_adv: float
    rho: float
    newcomer_strength: float = 0.0

    def _strength(self, team):
        if team in self.teams:
            i = self.teams.index(team)
            return self.attack[i], self.defence[i]
        return self.newcomer_strength, self.newcomer_strength

    def expected_goals(self, home, away):
        home_att, home_def = self._strength(home)
        away_att, away_def = self._strength(away)
        lam = np.exp(self.base + self.home_adv + home_att - away_def)
        mu = np.exp(self.base + away_att - home_def)
        return float(lam), float(mu)

    def score_matrix(self, home, away):
        """matrix[i, j] is the probability of the match ending i-j."""
        lam, mu = self.expected_goals(home, away)
        goals = np.arange(MAX_GOALS + 1)
        matrix = np.outer(poisson.pmf(goals, lam), poisson.pmf(goals, mu))
        matrix[0, 0] *= 1 - lam * mu * self.rho
        matrix[0, 1] *= 1 + lam * self.rho
        matrix[1, 0] *= 1 + mu * self.rho
        matrix[1, 1] *= 1 - self.rho
        return matrix / matrix.sum()

    def outcome(self, home, away):
        """(home win, draw, away win)."""
        m = self.score_matrix(home, away)
        return (float(np.tril(m, -1).sum()),
                float(np.trace(m)),
                float(np.triu(m, 1).sum()))


def _negative_log_likelihood(params, h, a, x, y, w, prior, shrink):
    n = len(prior)
    attack, defence = params[:n], params[n:2 * n]
    base, home_adv, rho = params[2 * n:]

    lam = np.exp(base + home_adv + attack[h] - defence[a])
    mu = np.exp(base + attack[a] - defence[h])

    s00 = (x == 0) & (y == 0)
    s01 = (x == 0) & (y == 1)
    s10 = (x == 1) & (y == 0)
    s11 = (x == 1) & (y == 1)

    tau = np.ones_like(lam)
    tau[s00] = 1 - lam[s00] * mu[s00] * rho
    tau[s01] = 1 + lam[s01] * rho
    tau[s10] = 1 + mu[s10] * rho
    tau[s11] = 1 - rho
    tau = np.clip(tau, 1e-10, None)

    loss = -np.sum(w * (x * np.log(lam) - lam + y * np.log(mu) - mu + np.log(tau)))
    loss += shrink * (np.sum((attack - prior) ** 2) + np.sum((defence - prior) ** 2))

    # Gradient with respect to log(lambda), log(mu) and rho.
    d_lam = x - lam
    d_mu = y - mu
    d_rho = np.zeros_like(lam)

    both = lam[s00] * mu[s00]
    d_lam[s00] -= both * rho / tau[s00]
    d_mu[s00] -= both * rho / tau[s00]
    d_rho[s00] = -both / tau[s00]
    d_lam[s01] += lam[s01] * rho / tau[s01]
    d_rho[s01] = lam[s01] / tau[s01]
    d_mu[s10] += mu[s10] * rho / tau[s10]
    d_rho[s10] = mu[s10] / tau[s10]
    d_rho[s11] = -1 / tau[s11]

    d_lam *= w
    d_mu *= w

    g_attack = np.bincount(h, d_lam, n) + np.bincount(a, d_mu, n)
    g_defence = -(np.bincount(a, d_lam, n) + np.bincount(h, d_mu, n))
    grad = np.concatenate([
        -g_attack + 2 * shrink * (attack - prior),
        -g_defence + 2 * shrink * (defence - prior),
        [-(d_lam.sum() + d_mu.sum()), -d_lam.sum(), -np.sum(w * d_rho)],
    ])
    return loss, grad


def fit(matches, as_of, settings=None, newcomer_teams=()):
    """Fit on every match played strictly before `as_of`."""
    settings = settings or Settings()
    past = [m for m in matches if m.played and m.date < as_of]
    if not past:
        raise ValueError(f"no results before {as_of}")

    teams = sorted({m.home for m in past} | {m.away for m in past} | set(newcomer_teams))
    index = {team: i for i, team in enumerate(teams)}
    h = np.array([index[m.home] for m in past])
    a = np.array([index[m.away] for m in past])
    x = np.array([m.home_goals for m in past], dtype=float)
    y = np.array([m.away_goals for m in past], dtype=float)
    age = np.array([(as_of - m.date).days for m in past], dtype=float)
    w = np.exp(-settings.decay * age)
    prior = np.array([-settings.promoted if t in newcomer_teams else 0.0 for t in teams])

    n = len(teams)
    start = np.concatenate([prior, prior, [0.1, 0.25, 0.0]])
    bounds = [(-3, 3)] * (2 * n) + [(-2, 2), (-1, 1), (-0.2, 0.2)]
    result = minimize(
        _negative_log_likelihood, start,
        args=(h, a, x, y, w, prior, settings.shrink),
        jac=True, method="L-BFGS-B", bounds=bounds,
    )
    if not result.success:
        raise RuntimeError(f"optimiser did not converge: {result.message}")

    p = result.x
    return Model(teams, p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1], p[2 * n + 2],
                 newcomer_strength=-settings.promoted)
