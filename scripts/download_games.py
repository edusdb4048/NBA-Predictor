
from pathlib import Path
import time
import pandas as pd
from nba_api.stats.endpoints import leaguegamelog

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

seasons = [
    "2022-23",
    "2023-24",
    "2024-25",
    "2025-26"
]

for season in seasons:
    print(f"Downloading NBA season {season}...", flush=True)

    try:
        response = leaguegamelog.LeagueGameLog(
            season=season,
            season_type_all_star="Regular Season",
            player_or_team_abbreviation="T",
            timeout=60
        )

        games = response.get_data_frames()[0]

        if games.empty:
            print(f"No data found for {season}")
            continue

        filename = RAW_DIR / f"nba_{season}.csv"
        games.to_csv(filename, index=False)

        print(f"Saved {len(games)} team game records.")
        time.sleep(3)

    except Exception as error:
        print(f"Error downloading {season}: {error}")

print("Historical data collection finished.")
