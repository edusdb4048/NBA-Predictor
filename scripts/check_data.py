
from pathlib import Path
import pandas as pd

base = Path(__file__).resolve().parent.parent
raw = base / "data" / "raw"
processed = base / "data" / "processed"

dataset = pd.read_csv(
    processed / "historical_games.csv",
    dtype={"GAME_ID": str}
)

print("=== DATASET VALIDATION ===")

for file in sorted(raw.glob("nba_*.csv")):
    df = pd.read_csv(file, dtype={"GAME_ID": str})

    total_rows = len(df)
    unique_games = df["GAME_ID"].nunique()
    duplicate_records = df.duplicated(
        subset=["GAME_ID", "TEAM_ID"]
    ).sum()

    print(f"\nSeason: {file.stem}")
    print("Team records:", total_rows)
    print("Unique game IDs:", unique_games)
    print("Duplicate team records:", duplicate_records)

print("\n=== FINAL DATASET ===")
print("Total games:", len(dataset))
print("Unique game IDs:", dataset["GAME_ID"].nunique())
print("Missing values:")
print(dataset.isnull().sum().to_string())

print("\nGames by season:")
dataset["GAME_DATE"] = pd.to_datetime(dataset["GAME_DATE"])
dataset["season_start"] = dataset["GAME_DATE"].dt.year.where(
    dataset["GAME_DATE"].dt.month >= 7,
    dataset["GAME_DATE"].dt.year - 1
)

print(dataset.groupby("season_start").size())
