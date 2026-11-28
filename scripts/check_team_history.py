
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

FILE = BASE_DIR / "data" / "processed" / "historical_games.csv"

df = pd.read_csv(FILE)

home = df[["SEASON", "home_team"]].copy()
home = home.rename(columns={"home_team": "TEAM"})

away = df[["SEASON", "away_team"]].copy()
away = away.rename(columns={"away_team": "TEAM"})

teams = pd.concat([home, away], ignore_index=True)

summary = teams.groupby(
    ["SEASON", "TEAM"]
).size().reset_index(name="games")

print("\n=== TEAM GAME COUNTS ===")

for season in sorted(summary["SEASON"].unique()):
    season_data = summary[
        summary["SEASON"] == season
    ].sort_values("games")

    print(f"\n=== {season} ===")
    print("Teams:", len(season_data))
    print("Minimum games:", season_data["games"].min())
    print("Maximum games:", season_data["games"].max())

    missing = season_data[
        season_data["games"] != 82
    ]

    if not missing.empty:
        print("\nTeams with fewer than 82 games:")
        print(missing.to_string(index=False))
    else:
        print("All teams have 82 games.")
