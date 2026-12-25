import argparse
import sys
from datetime import date

from .data import load, newcomers
from .evaluate import backtest
from .model import fit
from .simulate import simulate_season


def main(argv=None):
    parser = argparse.ArgumentParser(prog="laliga", description="La Liga match predictor")
    commands = parser.add_subparsers(dest="command", required=True)

    predict = commands.add_parser("predict", help="probabilities for one match")
    predict.add_argument("home")
    predict.add_argument("away")
    predict.add_argument("--as-of", type=date.fromisoformat, help="only use results before this date")

    test = commands.add_parser("backtest", help="walk-forward evaluation of one season")
    test.add_argument("--season", default="2025-26")

    sim = commands.add_parser("simulate", help="simulate the rest of a season")
    sim.add_argument("--season", default="2026-27")
    sim.add_argument("--runs", type=int, default=10_000)

    args = parser.parse_args(argv)
    matches = load()

    if args.command == "predict":
        teams = {m.home for m in matches}
        for name in (args.home, args.away):
            if name not in teams:
                sys.exit(f"Unknown team '{name}'. Choose from: {', '.join(sorted(teams))}")
        last = max(m.date for m in matches if m.played)
        as_of = args.as_of or date.fromordinal(last.toordinal() + 1)
        model = fit(matches, as_of, newcomer_teams=newcomers(matches, matches[-1].season))
        home, draw, away = model.outcome(args.home, args.away)
        lam, mu = model.expected_goals(args.home, args.away)
        matrix = model.score_matrix(args.home, args.away)
        likely = sorted(((matrix[i, j], i, j) for i in range(6) for j in range(6)), reverse=True)[:3]
        print(f"{args.home} v {args.away}  (results before {as_of})")
        print(f"  home {home:6.1%}   draw {draw:6.1%}   away {away:6.1%}")
        print(f"  expected goals {lam:.2f} - {mu:.2f}")
        print("  likely scores  " + ", ".join(f"{i}-{j} ({p:.0%})" for p, i, j in likely))

    elif args.command == "backtest":
        report = backtest(matches, args.season)
        print(f"Season {args.season}, {report.pop('matches')} matches\n")
        print(f"{'':24}{'log loss':>10}{'RPS':>10}{'Brier':>10}{'accuracy':>10}")
        for name, m in report.items():
            print(f"{name:24}{m['log_loss']:10.4f}{m['rps']:10.4f}{m['brier']:10.4f}{m['accuracy']:10.1%}")

    else:
        result = simulate_season(matches, args.season, args.runs)
        print(f"{args.season}: results up to {result['results_up_to']}, "
              f"{result['pending']} matches simulated {args.runs} times\n")
        print(f"{'':22}{'points':>8}{'title':>8}{'top 4':>8}{'down':>8}")
        for row in result["table"]:
            print(f"{row['team']:22}{row['points']:8.1f}{row['title']:8.1%}"
                  f"{row['top4']:8.1%}{row['relegation']:8.1%}")


if __name__ == "__main__":
    main()
