# laliga-predictor

Match probabilities and season simulations for La Liga, using the Dixon-Coles model (1997).
No machine learning library: the likelihood and its gradient are written out in
[`model.py`](src/laliga/model.py) and optimised with SciPy.

```
$ laliga predict Barcelona "Real Madrid"
Barcelona v Real Madrid  (results before 2026-09-21)
  home  51.1%   draw  22.3%   away  26.5%
  expected goals 1.94 - 1.35
  likely scores  1-1 (10%), 2-1 (9%), 1-0 (7%)
```

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

laliga predict Sevilla "Real Betis"
laliga backtest --season 2025-26
laliga simulate --season 2026-27
pytest
```

## How it works

Every team gets an attack and a defence strength, and there is one home advantage for the league.
Goals on each side are Poisson, with the low-score correction from the original paper, because
independent Poissons misjudge how often games end 0-0 or 1-1.

Two changes matter in practice:

- **Older results count less.** Each match is weighted by `exp(-0.001 * days_ago)`.
- **Promoted teams need a starting point.** They have no top-flight history, so they are pulled
  towards a strength slightly below average until their own results say otherwise.

## Does it work?

Walk-forward backtest: before each week the model is refitted using only matches already played.
The three settings (decay, shrinkage, promoted prior) were chosen on 2022-23 and 2023-24.
The two seasons below were not used to choose them. Lower is better except for accuracy.

| Season 2024-25          | log loss | RPS    | Brier  | accuracy |
|-------------------------|----------|--------|--------|----------|
| Dixon-Coles             | 0.9752   | 0.1967 | 0.5791 | 52.6%    |
| Historical frequencies  | 1.0714   | 0.2287 | 0.6478 | 44.5%    |
| Uniform                 | 1.0986   | 0.2352 | 0.6667 | 44.5%    |

| Season 2025-26          | log loss | RPS    | Brier  | accuracy |
|-------------------------|----------|--------|--------|----------|
| Dixon-Coles             | 0.9763   | 0.1997 | 0.5795 | 52.9%    |
| Historical frequencies  | 1.0504   | 0.2237 | 0.6329 | 48.9%    |
| Uniform                 | 1.0986   | 0.2370 | 0.6667 | 48.9%    |

Around 53% accuracy sounds low, but a football match has three outcomes and a lot of luck.
The probabilities are what the model is judged on.

## Limitations

- It only knows scores. Injuries, transfers, red cards and fixture congestion are invisible to it.
- It has not been compared with betting odds, which are the hard benchmark. Do not bet with it.
- A draw is almost never the most likely outcome, so accuracy misses nearly all of them.
- The simulator breaks ties on goal difference. La Liga looks at head-to-head results first.
- Strengths are fixed during a simulated season, which makes the title odds too confident.

## Data

Results come from [openfootball](https://github.com/openfootball/football.json), public domain.
The copy in `data/` has seven full seasons plus 2026-27 up to 20 September 2026.
Club names change spelling between seasons there, and a few goalless draws use a different
JSON shape, so [`update_data.py`](scripts/update_data.py) normalises both.
