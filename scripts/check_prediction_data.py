
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED = BASE_DIR / "data" / "processed"

GAMES_FILE = PROCESSED / "historical_games.csv"
RECOVERED_FILE = PROCESSED / "recovered_games.csv"
SCHEDULE_FILE = PROCESSED / "upcoming_games.csv"

games = pd.read_csv(GAMES_FILE, dtype={"GAME_ID": str})
recovered = pd.read_csv(RECOVERED_FILE, dtype={"GAME_ID": str})
schedule = pd.read_csv(SCHEDULE_FILE)

games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
recovered["GAME_DATE"] = pd.to_datetime(recovered["GAME_DATE"])
schedule["GAME_DATE"] = pd.to_datetime(
    schedule["GAME_DATE"], utc=True
)

# Build a complete team history
home = games[[
    "GAME_DATE", "home_team", "home_team_id",
    "home_points", "away_points", "home_win"
]].copy()

home.columns = [
    "GAME_DATE", "TEAM", "TEAM_ID",
    "PTS", "OPP_PTS", "WIN"
]

away = games[[
    "GAME_DATE", "away_team", "away_team_id",
    "away_points", "home_points", "home_win"
]].copy()

away.columns = [
    "GAME_DATE", "TEAM", "TEAM_ID",
    "PTS", "OPP_PTS", "HOME_WIN"
]

away["WIN"] = 1 - away["HOME_WIN"]
away = away.drop(columns=["HOME_WIN"])

extra = recovered[[
    "GAME_DATE", "TEAM_ABBREVIATION",
    "TEAM_ID", "PTS", "WL"
]].copy()

extra.columns = [
    "GAME_DATE", "TEAM", "TEAM_ID", "PTS", "WL"
]

extra["WIN"] = (extra["WL"] == "W").astype(int)
extra = extra.drop(columns=["WL", "PTS"])

history = pd.concat(
    [home, away],
    ignore_index=True
)

# Recovered games will be incorporated in the
# final feature generator using opponent scores.
# Here we only validate the available team history.

history = history.sort_values(
    ["TEAM_ID", "GAME_DATE"]
)

print("\n=== PREDICTION DATA VALIDATION ===")
print("Completed games:", games["GAME_ID"].nunique())
print("Recovered games:", recovered["GAME_ID"].nunique())
print("Upcoming games:", len(schedule))

print("\n=== CURRENT TEAM HISTORY ===")

latest = history.groupby("TEAM").agg(
    games_played=("WIN", "count"),
    last_game=("GAME_DATE", "max")
).sort_index()

print(latest.to_string())

print("\n=== CHECK UPCOMING TEAMS ===")

upcoming_teams = set(schedule["home_team"]).union(
    set(schedule["away_team"])
)

missing = sorted(upcoming_teams - set(latest.index))

if missing:
    print("Missing teams:", missing)
else:
    print("All upcoming teams have historical data!")

print("\nValidation complete.")
