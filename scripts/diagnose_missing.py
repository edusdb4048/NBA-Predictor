
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"

prepared = pd.read_csv(
    PROCESSED_DIR / "historical_games.csv",
    dtype={"GAME_ID": str}
)

recovered = pd.read_csv(
    PROCESSED_DIR / "recovered_games.csv",
    dtype={"GAME_ID": str}
)

all_records = []

for file in sorted(RAW_DIR.glob("nba_*.csv")):
    df = pd.read_csv(file, dtype={"GAME_ID": str})
    df["SEASON"] = file.stem.replace("nba_", "")
    all_records.append(df)

raw = pd.concat(all_records, ignore_index=True)

keys = ["SEASON", "GAME_ID"]

all_games = raw[keys].drop_duplicates()

accounted = pd.concat([
    prepared[keys],
    recovered[keys]
]).drop_duplicates()

missing = all_games.merge(
    accounted,
    on=keys,
    how="left",
    indicator=True
)

missing = missing[
    missing["_merge"] == "left_only"
][keys]

print("\n=== MISSING GAME DIAGNOSTIC ===")
print("Total unique raw games:", len(all_games))
print("Accounted games:", len(accounted))
print("Unaccounted games:", len(missing))

for _, game in missing.iterrows():
    records = raw[
        (raw["SEASON"] == game["SEASON"]) &
        (raw["GAME_ID"] == game["GAME_ID"])
    ]

    print("\n" + "=" * 55)
    print("Season:", game["SEASON"])
    print("Game ID:", game["GAME_ID"])

    columns = [
        "GAME_DATE",
        "TEAM_ABBREVIATION",
        "MATCHUP",
        "WL",
        "PTS"
    ]

    print(records[columns].to_string(index=False))

    print("Number of team records:", len(records))
