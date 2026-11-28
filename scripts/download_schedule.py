
from pathlib import Path
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo
import requests
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
OUTPUT_DIR = BASE_DIR / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "upcoming_games.csv"

API_URL = (
    "https://site.api.espn.com/apis/site/v2/"
    "sports/basketball/nba/scoreboard"
)

# NBA team abbreviation differences
TEAM_CODES = {
    "GS": "GSW",
    "NY": "NYK",
    "SA": "SAS",
    "NO": "NOP",
    "UTAH": "UTA",
    "WSH": "WAS"
}

def get_team(competitor):
    team = competitor["team"]

    abbreviation = team["abbreviation"].upper()
    abbreviation = TEAM_CODES.get(
        abbreviation, abbreviation
    )

    return {
        "id": int(team["id"]),
        "name": abbreviation
    }

print("\nDownloading upcoming NBA games...")

# Request eight calendar dates, starting today
today = datetime.now(timezone.utc).date()
games = []
seen = set()

for offset in range(8):
    date = today + timedelta(days=offset)

    params = {
        "dates": date.strftime("%Y%m%d"),
        "limit": 100
    }

    response = requests.get(
        API_URL,
        params=params,
        timeout=30
    )
    response.raise_for_status()

    data = response.json()

    for event in data.get("events", []):
        competition = event["competitions"][0]
        status = event["status"]["type"]

        # Only games that have not started
        if status["state"] != "pre":
            continue

        game_id = str(event["id"])

        if game_id in seen:
            continue

        competitors = competition["competitors"]

        home = next(
            team for team in competitors
            if team["homeAway"] == "home"
        )

        away = next(
            team for team in competitors
            if team["homeAway"] == "away"
        )

        home_team = get_team(home)
        away_team = get_team(away)

        games.append({
            "GAME_ID": game_id,
            "GAME_DATE": event["date"],
            "home_team": home_team["name"],
            "away_team": away_team["name"],
            "home_espn_id": home_team["id"],
            "away_espn_id": away_team["id"]
        })

        seen.add(game_id)

if not games:
    raise RuntimeError("No upcoming games returned; previous schedule retained.")
else:
    df = pd.DataFrame(games)

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"], utc=True
    )

    # Exclude games whose start time has passed
    now = pd.Timestamp.now(tz="UTC")
    df = df[df["GAME_DATE"] > now].copy()

    df = df.sort_values(
        ["GAME_DATE", "GAME_ID"]
    ).reset_index(drop=True)

    if df.empty:
        raise RuntimeError("No future games remain; previous schedule retained.")
    else:
        df.to_csv(OUTPUT_FILE, index=False)

        print("\n=== UPCOMING NBA GAMES ===")
        print("Games found:", len(df))

        print(
            df[[
                "GAME_DATE",
                "away_team",
                "home_team"
            ]].to_string(index=False)
        )

        print("\nSaved to:", OUTPUT_FILE)
