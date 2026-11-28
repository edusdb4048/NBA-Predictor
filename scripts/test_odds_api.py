
from pathlib import Path
import os
import requests
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

API_KEY = os.getenv("ODDS_API_KEY")

if not API_KEY:
    raise ValueError("ODDS_API_KEY not found in .env")

URL = "https://api.the-odds-api.com/v4/sports/basketball_nba/odds/"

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

if response.status_code != 200:
    print("API request failed:", response.status_code)
    raise SystemExit(1)

games = response.json()

print("\n=== NBA ODDS API TEST ===")
print("Games returned:", len(games))

print(
    "Requests remaining:",
    response.headers.get("x-requests-remaining", "Unknown")
)

print(
    "Requests used:",
    response.headers.get("x-requests-used", "Unknown")
)

print("\n=== FIRST 5 GAMES ===")

for game in games[:5]:
    print(
        game["away_team"],
        "@",
        game["home_team"],
        "|",
        game["commence_time"],
        "| Bookmakers:",
        len(game.get("bookmakers", []))
    )

print("\nConnection successful!")
