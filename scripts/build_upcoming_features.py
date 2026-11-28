
from pathlib import Path

import pandas as pd
import joblib


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

GAMES_FILE = DATA_DIR / "historical_games.csv"
RECOVERED_FILE = DATA_DIR / "recovered_games.csv"
SCHEDULE_FILE = DATA_DIR / "upcoming_games.csv"
ELO_FILE = DATA_DIR / "current_elo_ratings.csv"
OUTPUT_FILE = DATA_DIR / "upcoming_features.csv"

FEATURE_FILE = BASE_DIR / "models" / "feature_columns.pkl"

HOME_ADVANTAGE = 65


# Load data
games = pd.read_csv(
    GAMES_FILE,
    dtype={"GAME_ID": str}
)

recovered = pd.read_csv(
    RECOVERED_FILE,
    dtype={"GAME_ID": str}
)

schedule = pd.read_csv(
    SCHEDULE_FILE,
    dtype={"GAME_ID": str}
)

elo = pd.read_csv(ELO_FILE)
feature_columns = joblib.load(FEATURE_FILE)


# Convert dates
games["GAME_DATE"] = pd.to_datetime(
    games["GAME_DATE"]
)

recovered["GAME_DATE"] = pd.to_datetime(
    recovered["GAME_DATE"]
)

schedule["GAME_DATE"] = pd.to_datetime(
    schedule["GAME_DATE"],
    utc=True
)

# NBA game dates use Eastern Time
schedule["LOCAL_DATE"] = (
    schedule["GAME_DATE"]
    .dt.tz_convert("America/New_York")
    .dt.tz_localize(None)
    .dt.normalize()
)


# Build completed team history
home = games[[
    "SEASON", "GAME_ID", "GAME_DATE",
    "home_team", "home_points",
    "away_points", "home_win"
]].copy()

home.columns = [
    "SEASON", "GAME_ID", "GAME_DATE",
    "TEAM", "PTS_SCORED",
    "PTS_ALLOWED", "WIN"
]


away = games[[
    "SEASON", "GAME_ID", "GAME_DATE",
    "away_team", "away_points",
    "home_points", "home_win"
]].copy()

away.columns = [
    "SEASON", "GAME_ID", "GAME_DATE",
    "TEAM", "PTS_SCORED",
    "PTS_ALLOWED", "HOME_WIN"
]

away["WIN"] = 1 - away["HOME_WIN"]
away = away.drop(columns=["HOME_WIN"])


history = pd.concat(
    [home, away],
    ignore_index=True
)


# Add recovered completed games
if len(recovered) > 0:
    extra = recovered[[
        "SEASON", "GAME_ID", "GAME_DATE",
        "TEAM_ABBREVIATION", "PTS", "WL"
    ]].copy()

    extra = extra.rename(columns={
        "TEAM_ABBREVIATION": "TEAM",
        "PTS": "PTS_SCORED"
    })

    extra["WIN"] = extra["WL"].map({
        "W": 1,
        "L": 0
    })

    opponents = extra[[
        "SEASON", "GAME_ID",
        "TEAM", "PTS_SCORED"
    ]].copy()

    opponents = opponents.rename(columns={
        "TEAM": "OPP_TEAM",
        "PTS_SCORED": "PTS_ALLOWED"
    })

    extra = extra.merge(
        opponents,
        on=["SEASON", "GAME_ID"],
        how="inner"
    )

    extra = extra[
        extra["TEAM"] != extra["OPP_TEAM"]
    ]

    extra = extra[[
        "SEASON", "GAME_ID", "GAME_DATE",
        "TEAM", "PTS_SCORED",
        "PTS_ALLOWED", "WIN"
    ]]

    history = pd.concat(
        [history, extra],
        ignore_index=True
    )


# Clean history
history = history.dropna(
    subset=["PTS_SCORED", "PTS_ALLOWED", "WIN"]
)

history = history.drop_duplicates(
    subset=["SEASON", "GAME_ID", "TEAM"]
)

history["POINT_DIFF"] = (
    history["PTS_SCORED"] -
    history["PTS_ALLOWED"]
)

history = history.sort_values(
    ["TEAM", "GAME_DATE", "GAME_ID"]
).reset_index(drop=True)


# Current Elo ratings
elo_map = dict(
    zip(elo["TEAM"], elo["ELO"])
)


# Last 5 completed games
def team_stats(team, game_date):
    team_games = history[
        (history["TEAM"] == team) &
        (history["GAME_DATE"] < game_date)
    ].sort_values(
        ["GAME_DATE", "GAME_ID"]
    )

    if len(team_games) == 0:
        raise ValueError(
            f"No completed games found for {team}"
        )

    recent = team_games.tail(5)

    return {
        "win_pct_last5": recent["WIN"].mean(),
        "points_scored_last5": recent["PTS_SCORED"].mean(),
        "points_allowed_last5": recent["PTS_ALLOWED"].mean(),
        "point_diff_last5": recent["POINT_DIFF"].mean()
    }


# Rest days: completed and scheduled games
def scheduled_rest_days(team, game_date):
    completed = history[
        (history["TEAM"] == team) &
        (history["GAME_DATE"] < game_date)
    ]

    previous_dates = []

    if len(completed) > 0:
        previous_dates.append(
            completed["GAME_DATE"].max()
        )

    earlier_games = schedule[
        (schedule["LOCAL_DATE"] < game_date) &
        (
            (schedule["home_team"] == team) |
            (schedule["away_team"] == team)
        )
    ]

    if len(earlier_games) > 0:
        previous_dates.append(
            earlier_games["LOCAL_DATE"].max()
        )

    if len(previous_dates) == 0:
        raise ValueError(
            f"No previous game found for {team}"
        )

    last_game = max(previous_dates)

    return max(
        (game_date - last_game).days - 1,
        0
    )


# Build features for upcoming games
rows = []

for _, game in schedule.iterrows():
    home_team = game["home_team"]
    away_team = game["away_team"]
    game_date = game["LOCAL_DATE"]

    home_stats = team_stats(
        home_team, game_date
    )

    away_stats = team_stats(
        away_team, game_date
    )

    home_rest = scheduled_rest_days(
        home_team, game_date
    )

    away_rest = scheduled_rest_days(
        away_team, game_date
    )

    if home_team not in elo_map:
        raise ValueError(
            f"Missing Elo rating for {home_team}"
        )

    if away_team not in elo_map:
        raise ValueError(
            f"Missing Elo rating for {away_team}"
        )

    home_elo = elo_map[home_team]
    away_elo = elo_map[away_team]

    elo_difference = (
        home_elo + HOME_ADVANTAGE - away_elo
    )

    elo_probability = 1 / (
        1 + 10 ** (-elo_difference / 400)
    )

    row = {
        "GAME_ID": game["GAME_ID"],
        "GAME_DATE": game["GAME_DATE"],
        "home_team": home_team,
        "away_team": away_team,

        "home_win_pct_last5":
            home_stats["win_pct_last5"],

        "away_win_pct_last5":
            away_stats["win_pct_last5"],

        "home_points_scored_last5":
            home_stats["points_scored_last5"],

        "away_points_scored_last5":
            away_stats["points_scored_last5"],

        "home_points_allowed_last5":
            home_stats["points_allowed_last5"],

        "away_points_allowed_last5":
            away_stats["points_allowed_last5"],

        "home_point_diff_last5":
            home_stats["point_diff_last5"],

        "away_point_diff_last5":
            away_stats["point_diff_last5"],

        "home_rest_days": home_rest,
        "away_rest_days": away_rest,

        "home_elo": home_elo,
        "away_elo": away_elo,

        "elo_difference": elo_difference,
        "elo_home_probability": elo_probability
    }

    rows.append(row)


upcoming = pd.DataFrame(rows)


# Validate feature columns
missing_columns = [
    column
    for column in feature_columns
    if column not in upcoming.columns
]

if len(missing_columns) > 0:
    raise ValueError(
        f"Missing model columns: {missing_columns}"
    )

missing_values = upcoming[
    feature_columns
].isna().sum().sum()

if missing_values > 0:
    raise ValueError(
        f"Found {missing_values} missing feature values"
    )


# Preserve model feature order
metadata_columns = [
    "GAME_ID", "GAME_DATE",
    "home_team", "away_team"
]

upcoming = upcoming[
    metadata_columns + list(feature_columns)
]

upcoming.to_csv(
    OUTPUT_FILE,
    index=False
)


print("\n=== UPCOMING FEATURES COMPLETE ===")
print("Upcoming games:", len(upcoming))
print("Model features:", len(feature_columns))
print("Missing feature values:", missing_values)

print("\n=== FIRST 10 GAMES ===")

print(
    upcoming[[
        "away_team",
        "home_team",
        "away_rest_days",
        "home_rest_days",
        "elo_home_probability"
    ]].head(10).to_string(index=False)
)

print("\nSaved to:", OUTPUT_FILE)
