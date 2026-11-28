
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
OUTPUT_DIR = BASE_DIR / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

all_games = []

# Read all original NBA files
for file in sorted(RAW_DIR.glob("nba_*.csv")):
    df = pd.read_csv(
        file,
        dtype={"GAME_ID": str}
    )

    df["SEASON"] = file.stem.replace("nba_", "")
    df["GAME_ID"] = df["GAME_ID"].str.zfill(10)

    all_games.append(df)

games = pd.concat(all_games, ignore_index=True)

# Find games without a standard home matchup
home_games = games[
    games["MATCHUP"].str.contains(
        "vs.", regex=False, na=False
    )
]

all_ids = games[["SEASON", "GAME_ID"]].drop_duplicates()

home_ids = home_games[
    ["SEASON", "GAME_ID"]
].drop_duplicates()

missing = all_ids.merge(
    home_ids,
    on=["SEASON", "GAME_ID"],
    how="left",
    indicator=True
)

missing = missing[
    missing["_merge"] == "left_only"
][["SEASON", "GAME_ID"]]

# Recover both team records for each missing game
recovered = games.merge(
    missing,
    on=["SEASON", "GAME_ID"],
    how="inner"
)

recovered = recovered.sort_values(
    ["SEASON", "GAME_DATE", "GAME_ID", "TEAM_ID"]
)

# Save recovered team results
output_file = OUTPUT_DIR / "recovered_games.csv"

recovered.to_csv(output_file, index=False)

print("\n=== RECOVERED GAMES ===")
print("Games recovered:", len(missing))
print("Team records:", len(recovered))

print("\nRecovered games by season:")
print(missing.groupby("SEASON").size())

print("\nSaved to:", output_file)
