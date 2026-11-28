
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

GAMES_FILE = (
    BASE_DIR / "data" / "processed" /
    "historical_games.csv"
)

SCHEDULE_FILE = (
    BASE_DIR / "data" / "processed" /
    "upcoming_games.csv"
)

games = pd.read_csv(GAMES_FILE)
schedule = pd.read_csv(SCHEDULE_FILE)

home = games[[
    "home_team", "home_team_id"
]].copy()

home.columns = ["TEAM", "NBA_ID"]

away = games[[
    "away_team", "away_team_id"
]].copy()

away.columns = ["TEAM", "NBA_ID"]

teams = pd.concat(
    [home, away],
    ignore_index=True
).drop_duplicates()

teams = teams.sort_values("TEAM")

print("\n=== NBA TEAM MAPPING ===")
print(teams.to_string(index=False))

print("\nTotal NBA teams:", teams["TEAM"].nunique())

# Check upcoming teams against historical teams
upcoming = set(
    schedule["home_team"]
).union(set(schedule["away_team"]))

known = set(teams["TEAM"])

missing = sorted(upcoming - known)

print("\n=== SCHEDULE VALIDATION ===")

if missing:
    print("Unmatched teams:", missing)
else:
    print("All upcoming teams matched successfully!")

print("Upcoming games:", len(schedule))
