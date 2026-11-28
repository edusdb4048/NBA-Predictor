
from pathlib import Path
from datetime import datetime, timezone
import os
import json

import pandas as pd
import requests
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "nba_moneyline_odds.csv"

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("ODDS_API_KEY")

if not API_KEY:
    raise ValueError("ODDS_API_KEY not found in .env")


TEAM_NAMES = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "Los Angeles Clippers": "LAC",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS"
}


URL = (
    "https://api.the-odds-api.com/v4/"
    "sports/basketball_nba/odds/"
)

params = {
    "apiKey": API_KEY,
    "regions": "us",
    "markets": "h2h",
    "oddsFormat": "american"
}

try:
    response = requests.get(URL, params=params, timeout=30)
except requests.RequestException:
    raise RuntimeError("Odds API connection failed. Check network access and retry.") from None

# Persist quota headers even when the provider returns an error.
usage_file = OUTPUT_FILE.parent / "api_usage.json"
usage_file.parent.mkdir(parents=True, exist_ok=True)
usage = {
    "remaining": response.headers.get("x-requests-remaining"),
    "used": response.headers.get("x-requests-used"),
    "last_cost": response.headers.get("x-requests-last"),
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary_usage = usage_file.with_suffix(".tmp")
temporary_usage.write_text(json.dumps(usage, indent=2), encoding="utf-8")
temporary_usage.replace(usage_file)
# Avoid including the request URL (and API key) in HTTP exceptions/logs.
if not response.ok:
    raise RuntimeError(f"Odds API returned HTTP {response.status_code}. Check your API plan and key.")

games = response.json()

rows = []
downloaded_at = datetime.now(timezone.utc).isoformat()

for game in games:
    home_team = TEAM_NAMES.get(game["home_team"])
    away_team = TEAM_NAMES.get(game["away_team"])

    if home_team is None or away_team is None:
        print(
            "Unknown team:",
            game["home_team"],
            game["away_team"]
        )
        continue

    for bookmaker in game.get("bookmakers", []):
        for market in bookmaker.get("markets", []):
            if market.get("key") != "h2h":
                continue

            prices = {}

            for outcome in market.get("outcomes", []):
                prices[outcome["name"]] = outcome["price"]

            home_odds = prices.get(game["home_team"])
            away_odds = prices.get(game["away_team"])

            if home_odds is None or away_odds is None:
                continue

            rows.append({
                "event_id": game["id"],
                "commence_time": game["commence_time"],
                "home_team": home_team,
                "away_team": away_team,
                "bookmaker": bookmaker["key"],
                "bookmaker_title": bookmaker["title"],
                "home_moneyline": home_odds,
                "away_moneyline": away_odds,
                "last_update": market.get("last_update"),
                "downloaded_at": downloaded_at
            })


columns = [
    "event_id",
    "commence_time",
    "home_team",
    "away_team",
    "bookmaker",
    "bookmaker_title",
    "home_moneyline",
    "away_moneyline",
    "last_update",
    "downloaded_at"
]

df = pd.DataFrame(rows, columns=columns)

if df.empty:
    raise ValueError("No NBA moneyline odds available.")

df = df.drop_duplicates(
    subset=["event_id", "bookmaker"]
)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

df.to_csv(OUTPUT_FILE, index=False)


print("\n=== NBA MONEYLINE ODDS ===")
print("Games with odds:", df["event_id"].nunique())
print("Bookmakers:", df["bookmaker"].nunique())
print("Total odds records:", len(df))

print(
    "API credits remaining:",
    response.headers.get("x-requests-remaining", "Unknown")
)

print("\n=== FIRST 10 RECORDS ===")

print(
    df[[
        "away_team",
        "home_team",
        "bookmaker_title",
        "away_moneyline",
        "home_moneyline"
    ]].head(10).to_string(index=False)
)

print("\nSaved to:", OUTPUT_FILE)
