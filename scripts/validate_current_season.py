
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_FILE = BASE_DIR / "data" / "raw" / "nba_2026-27.csv"

df = pd.read_csv(RAW_FILE, dtype={"GAME_ID": str})

print("\n=== CURRENT SEASON VALIDATION ===")

total_games = df["GAME_ID"].nunique()

valid_games = []
incomplete_games = []

for game_id, game in df.groupby("GAME_ID"):

    results = game["WL"].dropna().tolist()

    if (
        len(game) == 2
        and len(results) == 2
        and sorted(results) == ["L", "W"]
    ):
        valid_games.append(game_id)
    else:
        incomplete_games.append(game_id)

print("Total games downloaded:", total_games)
print("Completed games:", len(valid_games))
print("Incomplete/invalid games:", len(incomplete_games))

if incomplete_games:
    print("\n=== INCOMPLETE/INVALID GAMES ===")

    for game_id in incomplete_games:
        game = df[df["GAME_ID"] == game_id]

        print("\nGame ID:", game_id)
        print(
            game[
                ["GAME_DATE", "MATCHUP", "WL", "PTS"]
            ].to_string(index=False)
        )

print("\nValidation complete.")
