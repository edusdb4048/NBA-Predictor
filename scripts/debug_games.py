
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

for season in ["2024-25", "2025-26"]:
    path = RAW_DIR / f"nba_{season}.csv"

    df = pd.read_csv(path, dtype={"GAME_ID": str})

    df["GAME_ID"] = df["GAME_ID"].str.zfill(10)

    home = df[
        df["MATCHUP"].str.contains(
            "vs.", regex=False, na=False
        )
    ]

    away = df[
        df["MATCHUP"].str.contains(
            "@", regex=False, na=False
        )
    ]

    all_ids = set(df["GAME_ID"])
    home_ids = set(home["GAME_ID"])
    away_ids = set(away["GAME_ID"])

    missing_home = all_ids - home_ids
    missing_away = all_ids - away_ids

    print(f"\n=== {season} ===")
    print("Total games:", len(all_ids))
    print("Home records:", len(home))
    print("Away records:", len(away))
    print("Missing home IDs:", len(missing_home))
    print("Missing away IDs:", len(missing_away))

    problem_ids = missing_home | missing_away

    if problem_ids:
        print("\nProblematic games:")

        columns = [
            "GAME_ID",
            "GAME_DATE",
            "TEAM_ABBREVIATION",
            "MATCHUP",
            "WL",
            "PTS"
        ]

        print(
            df[df["GAME_ID"].isin(problem_ids)][columns]
            .sort_values("GAME_ID")
            .to_string(index=False)
        )
