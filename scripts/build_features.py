
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED = BASE_DIR / "data" / "processed"

GAMES_FILE = PROCESSED / "historical_games.csv"
RECOVERED_FILE = PROCESSED / "recovered_games.csv"
OUTPUT_FILE = PROCESSED / "model_features.csv"

games = pd.read_csv(GAMES_FILE, dtype={"GAME_ID": str})
recovered = pd.read_csv(
    RECOVERED_FILE,
    dtype={"GAME_ID": str}
)

games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
recovered["GAME_DATE"] = pd.to_datetime(
    recovered["GAME_DATE"]
)

# Normal home team records
home = games[[
    "SEASON", "GAME_ID", "GAME_DATE",
    "home_team_id", "home_team",
    "home_points", "away_points", "home_win"
]].copy()

home.columns = [
    "SEASON", "GAME_ID", "GAME_DATE",
    "TEAM_ID", "TEAM", "PTS_SCORED",
    "PTS_ALLOWED", "WIN"
]

# Normal away team records
away = games[[
    "SEASON", "GAME_ID", "GAME_DATE",
    "away_team_id", "away_team",
    "away_points", "home_points", "home_win"
]].copy()

away.columns = [
    "SEASON", "GAME_ID", "GAME_DATE",
    "TEAM_ID", "TEAM", "PTS_SCORED",
    "PTS_ALLOWED", "HOME_WIN"
]

away["WIN"] = 1 - away["HOME_WIN"]
away = away.drop(columns=["HOME_WIN"])

# Recovered team records
extra = recovered[[
    "SEASON", "GAME_ID", "GAME_DATE",
    "TEAM_ID", "TEAM_ABBREVIATION", "PTS", "WL"
]].copy()

extra = extra.rename(columns={
    "TEAM_ABBREVIATION": "TEAM",
    "PTS": "PTS_SCORED"
})

extra["WIN"] = (extra["WL"] == "W").astype(int)
extra = extra.drop(columns=["WL"])

# Opponent points for recovered games
opponents = extra[[
    "SEASON", "GAME_ID", "TEAM_ID", "PTS_SCORED"
]].copy()

opponents = opponents.rename(columns={
    "TEAM_ID": "OPPONENT_ID",
    "PTS_SCORED": "PTS_ALLOWED"
})

extra = extra.merge(
    opponents,
    on=["SEASON", "GAME_ID"],
    how="inner"
)

extra = extra[
    extra["TEAM_ID"] != extra["OPPONENT_ID"]
].drop(columns=["OPPONENT_ID"])

# Combine all team histories
teams = pd.concat(
    [home, away, extra],
    ignore_index=True
)

teams["POINT_DIFF"] = (
    teams["PTS_SCORED"] - teams["PTS_ALLOWED"]
)

teams = teams.sort_values(
    ["TEAM_ID", "GAME_DATE", "GAME_ID"]
).reset_index(drop=True)

# Pregame rolling statistics
group = teams.groupby("TEAM_ID", group_keys=False)

for column, name in [
    ("WIN", "win_pct_last5"),
    ("PTS_SCORED", "points_scored_last5"),
    ("PTS_ALLOWED", "points_allowed_last5"),
    ("POINT_DIFF", "point_diff_last5")
]:
    teams[name] = group[column].transform(
        lambda x: x.shift(1).rolling(
            5, min_periods=1
        ).mean()
    )

# Rest days
teams["rest_days"] = (
    teams["GAME_DATE"] -
    group["GAME_DATE"].shift(1)
).dt.days.sub(1).clip(lower=0)

features = teams[[
    "SEASON", "GAME_ID", "TEAM_ID",
    "win_pct_last5",
    "points_scored_last5",
    "points_allowed_last5",
    "point_diff_last5",
    "rest_days"
]].copy()

# Merge home features
home_features = features.add_prefix("home_")
home_features = home_features.rename(columns={
    "home_SEASON": "SEASON",
    "home_GAME_ID": "GAME_ID",
    "home_TEAM_ID": "home_team_id"
})

dataset = games.merge(
    home_features,
    on=["SEASON", "GAME_ID", "home_team_id"],
    how="left",
    validate="one_to_one"
)

# Merge away features
away_features = features.add_prefix("away_")
away_features = away_features.rename(columns={
    "away_SEASON": "SEASON",
    "away_GAME_ID": "GAME_ID",
    "away_TEAM_ID": "away_team_id"
})

dataset = dataset.merge(
    away_features,
    on=["SEASON", "GAME_ID", "away_team_id"],
    how="left",
    validate="one_to_one"
)

dataset = dataset.sort_values(
    ["GAME_DATE", "GAME_ID"]
).reset_index(drop=True)

dataset.to_csv(OUTPUT_FILE, index=False)

print("\n=== FEATURES REBUILT ===")
print("Total team records:", len(teams))
print("Total training games:", len(dataset))
print("Total columns:", len(dataset.columns))
print("\nSaved to:", OUTPUT_FILE)
