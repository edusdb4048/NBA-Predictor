
from pathlib import Path
import pandas as pd

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load historical NBA seasons
files = sorted(RAW_DIR.glob("nba_*.csv"))

if not files:
    raise RuntimeError("No NBA CSV files found.")

all_games = []

for file in files:
    df = pd.read_csv(file, dtype={"GAME_ID": str})

    # Identify season from filename
    df["SEASON"] = file.stem.replace("nba_", "")

    all_games.append(df)

games = pd.concat(all_games, ignore_index=True)

# Format game IDs and dates
games["GAME_ID"] = games["GAME_ID"].str.zfill(10)
games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])

# Remove duplicate team records within seasons
games = games.drop_duplicates(
    subset=["SEASON", "GAME_ID", "TEAM_ID"]
)

# Separate home and away teams
home = games[
    games["MATCHUP"].str.contains(
        "vs.", regex=False, na=False
    )
].copy()

away = games[
    games["MATCHUP"].str.contains(
        "@", regex=False, na=False
    )
].copy()

# Keep completed games only
home = home[home["WL"].isin(["W", "L"])]
away = away[away["WL"].isin(["W", "L"])]

# Select home team columns
home = home[[
    "SEASON",
    "GAME_ID",
    "GAME_DATE",
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "PTS",
    "WL"
]]

# Select away team columns
away = away[[
    "SEASON",
    "GAME_ID",
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "PTS",
    "WL"
]]

# Rename home team columns
home = home.rename(columns={
    "TEAM_ID": "home_team_id",
    "TEAM_ABBREVIATION": "home_team",
    "PTS": "home_points",
    "WL": "home_result"
})

# Rename away team columns
away = away.rename(columns={
    "TEAM_ID": "away_team_id",
    "TEAM_ABBREVIATION": "away_team",
    "PTS": "away_points",
    "WL": "away_result"
})

# Remove duplicate game records within seasons
home = home.drop_duplicates(
    subset=["SEASON", "GAME_ID"]
)

away = away.drop_duplicates(
    subset=["SEASON", "GAME_ID"]
)

# Combine home and away teams
dataset = home.merge(
    away,
    on=["SEASON", "GAME_ID"],
    how="inner",
    validate="one_to_one"
)

# Identify the winning team
dataset["home_win"] = (
    dataset["home_points"] > dataset["away_points"]
).astype(int)

# Sort games chronologically
dataset = dataset.sort_values(
    ["GAME_DATE", "GAME_ID"]
).reset_index(drop=True)

# Validate each season
expected_games = games.groupby("SEASON")["GAME_ID"].nunique()
actual_games = dataset.groupby("SEASON")["GAME_ID"].nunique()

print("\n=== SEASON VALIDATION ===")

for season in sorted(expected_games.index):
    expected = expected_games[season]
    actual = actual_games.get(season, 0)

    print(f"{season}: {actual}/{expected} games")

    if actual != expected:
        print(
            f"Warning: {expected - actual} games "
            f"have ambiguous home/away records."
        )

# Save processed dataset
output_file = OUTPUT_DIR / "historical_games.csv"

dataset.to_csv(output_file, index=False)

print("\nDataset created successfully!")
print("Total games:", len(dataset))
print("Home wins:", dataset["home_win"].sum())
print("Away wins:", (dataset["home_win"] == 0).sum())

print("\nSample games:")

print(dataset[[
    "GAME_DATE",
    "home_team",
    "away_team",
    "home_points",
    "away_points",
    "home_win"
]].head(10).to_string(index=False))

print("\nSaved to:", output_file)
