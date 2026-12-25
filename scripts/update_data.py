"""Rebuild data/matches.csv from openfootball (public domain, CC0).

    git clone --depth 1 https://github.com/openfootball/football.json /tmp/football.json
    python scripts/update_data.py /tmp/football.json
"""
import csv
import json
import sys
from pathlib import Path

SEASONS = ["2019-20", "2020-21", "2021-22", "2022-23",
           "2023-24", "2024-25", "2025-26", "2026-27"]

# The source spells some clubs differently from one season to the next.
ALIASES = {
    "Athletic Club": "Athletic Club",
    "Atlético Madrid": "Atlético de Madrid",
    "Club Atlético de Madrid": "Atlético de Madrid",
    "CA Osasuna": "Osasuna",
    "CD Alavés": "Alavés", "Deportivo Alavés": "Alavés",
    "CD Leganés": "Leganés",
    "Espanyol Barcelona": "Espanyol", "RCD Espanyol de Barcelona": "Espanyol",
    "FC Barcelona": "Barcelona",
    "Getafe CF": "Getafe",
    "Granada CF": "Granada",
    "Levante UD": "Levante",
    "RC Celta de Vigo": "Celta", "Celta Vigo": "Celta", "RC Celta": "Celta",
    "RCD Mallorca": "Mallorca",
    "Rayo Vallecano de Madrid": "Rayo Vallecano",
    "Real Betis Balompié": "Real Betis", "Real Betis": "Real Betis",
    "Real Madrid CF": "Real Madrid", "Real Madrid": "Real Madrid",
    "Real Sociedad de Fútbol": "Real Sociedad",
    "Real Valladolid CF": "Valladolid", "Real Valladolid": "Valladolid",
    "Real Racing Club de Santander": "Racing de Santander",
    "RC Deportivo La Coruña": "Deportivo",
    "Sevilla FC": "Sevilla",
    "Valencia CF": "Valencia",
    "Villarreal CF": "Villarreal",
    "SD Eibar": "Eibar",
    "SD Huesca": "Huesca",
    "Cádiz CF": "Cádiz",
    "Elche CF": "Elche",
    "UD Almería": "Almería",
    "UD Las Palmas": "Las Palmas",
    "Girona FC": "Girona",
    "Málaga CF": "Málaga",
    "Real Oviedo": "Oviedo",
}


def full_time(score):
    # Most matches: {"ft": [2, 1], "ht": [1, 0]}. Some goalless ones are just [0, 0].
    if isinstance(score, dict):
        return score.get("ft")
    return score


def main(source):
    rows = []
    for season in SEASONS:
        path = Path(source) / season / "es.1.json"
        for match in json.loads(path.read_text(encoding="utf-8"))["matches"]:
            result = full_time(match.get("score"))
            home, away = match["team1"], match["team2"]
            rows.append({
                "season": season,
                "date": match["date"],
                "home": ALIASES.get(home, home),
                "away": ALIASES.get(away, away),
                "home_goals": result[0] if result else "",
                "away_goals": result[1] if result else "",
            })
    rows.sort(key=lambda r: (r["date"], r["home"]))
    out = Path(__file__).resolve().parent.parent / "data" / "matches.csv"
    with out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    played = sum(1 for r in rows if r["home_goals"] != "")
    print(f"{len(rows)} matches written, {played} with a result")


if __name__ == "__main__":
    main(sys.argv[1])
