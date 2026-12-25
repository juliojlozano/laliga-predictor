import csv
from dataclasses import dataclass
from datetime import date
from pathlib import Path

DEFAULT_CSV = Path(__file__).resolve().parents[2] / "data" / "matches.csv"


@dataclass(frozen=True)
class Match:
    season: str
    date: date
    home: str
    away: str
    home_goals: int | None = None
    away_goals: int | None = None

    @property
    def played(self):
        return self.home_goals is not None


def load(path=DEFAULT_CSV):
    with open(path, newline="", encoding="utf-8") as fh:
        return [
            Match(
                season=row["season"],
                date=date.fromisoformat(row["date"]),
                home=row["home"],
                away=row["away"],
                home_goals=int(row["home_goals"]) if row["home_goals"] else None,
                away_goals=int(row["away_goals"]) if row["away_goals"] else None,
            )
            for row in csv.DictReader(fh)
        ]


def newcomers(matches, season):
    """Teams in `season` that did not play the season before (promoted sides)."""
    seasons = sorted({m.season for m in matches})
    index = seasons.index(season)
    if index == 0:
        return set()
    before = {m.home for m in matches if m.season == seasons[index - 1]}
    return {m.home for m in matches if m.season == season} - before
