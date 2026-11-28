
from pathlib import Path
from nba_api.stats.endpoints import leaguegamelog
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"

RAW_DIR.mkdir(parents=True, exist_ok=True)

SEASON = "2026-27"

print(f"\nDownloading NBA season {SEASON}...")

log = leaguegamelog.LeagueGameLog(
    season=SEASON,
    season_type_all_star="Regular Season",
    player_or_team_abbreviation="T",
    timeout=60
)

df = log.get_data_frames()[0]

if df.empty:
    raise RuntimeError("No season data returned; previous results retained.")
else:
    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    df = df.sort_values(
        ["GAME_DATE", "GAME_ID"]
    ).reset_index(drop=True)

    output = RAW_DIR / f"nba_{SEASON}.csv"

    df.to_csv(output, index=False)

    print("\n=== CURRENT SEASON DOWNLOADED ===")
    print("Team records:", len(df))
    print("Unique games:", df["GAME_ID"].nunique())
    print("First game:", df["GAME_DATE"].min().date())
    print("Latest game:", df["GAME_DATE"].max().date())
    print("\nSaved to:", output)
