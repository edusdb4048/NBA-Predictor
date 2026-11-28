
from pathlib import Path

import pandas as pd
import numpy as np
from pregame_archive import snapshot, previous_prices


BASE_DIR = Path(__file__).resolve().parent.parent

PREDICTIONS_FILE = (
    BASE_DIR / "predictions" / "upcoming_predictions.csv"
)

ODDS_FILE = (
    BASE_DIR / "data" / "processed" / "nba_moneyline_odds.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "predictions" / "moneyline_value.csv"
)


# Convert American odds to decimal odds
def american_to_decimal(odds):
    if not np.isfinite(odds) or abs(odds)<100:
        raise ValueError(f"Invalid American odds: {odds}")

    if odds > 0:
        return 1 + odds / 100

    if odds < 0:
        return 1 + 100 / abs(odds)

    raise ValueError("Invalid moneyline odds: 0")


# Load files
predictions = pd.read_csv(PREDICTIONS_FILE)
odds = pd.read_csv(ODDS_FILE)

print("\n=== AVAILABLE PREDICTION COLUMNS ===")
print(predictions.columns.tolist())


# Identify the home-win probability column
probability_candidates = [
    "adjusted_home_probability",
    "ensemble_probability",
    "ensemble_home_probability",
    "home_win_probability"
]

probability_column = None

for column in probability_candidates:
    if column in predictions.columns:
        probability_column = column
        break

if probability_column is None:
    raise ValueError(
        "Cannot find home-win probability column. "
        "Check the printed column names."
    )


# Convert scheduled times to UTC
predictions["GAME_DATE"] = pd.to_datetime(
    predictions["GAME_DATE"],
    utc=True
)

odds["commence_time"] = pd.to_datetime(
    odds["commence_time"],
    utc=True
)

# Match games using teams and scheduled dates
predictions["match_date"] = (
    predictions["GAME_DATE"]
    .dt.tz_convert("America/New_York")
    .dt.date
)

odds["match_date"] = (
    odds["commence_time"]
    .dt.tz_convert("America/New_York")
    .dt.date
)

# Verify each prediction is unique
if predictions.duplicated(
    ["home_team", "away_team", "match_date"]
).any():
    raise ValueError(
        "Duplicate prediction for the same matchup and date."
    )

# Match odds with the correct predicted game
merged = odds.merge(
    predictions,
    on=["home_team", "away_team", "match_date"],
    how="inner",
    validate="many_to_one",
    suffixes=("_odds", "_prediction")
)

# Verify that scheduled tipoffs are reasonably close
time_difference = (
    merged["commence_time"] -
    merged["GAME_DATE"]
).abs()

merged = merged[
    time_difference <= pd.Timedelta(hours=3)
].copy()

if merged.empty:
    raise ValueError(
        "No matching games between odds and predictions."
    )


# Only a pregame capture can support a pregame quote.
for field in ("downloaded_at","last_update","player_data_checked_utc"):
    merged[field]=pd.to_datetime(merged.get(field),utc=True,errors="coerce")
cutoff=merged[["GAME_DATE","commence_time"]].min(axis=1)
merged=merged[(merged.downloaded_at<cutoff)&(merged.last_update<=merged.downloaded_at)&
              (merged.player_data_checked_utc<cutoff)].copy()
if merged.empty:
    raise ValueError("No timestamped pregame quotes and predictions")
for side in ("home","away"):
    merged[side+"_implied"]=1/merged[side+"_moneyline"].map(american_to_decimal)
merged["booksum"]=merged.home_implied+merged.away_implied
merged["fair_home"]=merged.home_implied/merged.booksum
merged["market_consensus_home"]=merged.groupby("event_id").fair_home.transform("median")
# Convert probabilities and calculate EV
rows = []
previous = previous_prices(merged.downloaded_at.min())

for _, game in merged.iterrows():
    home_probability = float(
        game[probability_column]
    )

    away_probability = 1 - home_probability

    for side, probability, moneyline in [
        (
            "home",
            home_probability,
            game["home_moneyline"]
        ),
        (
            "away",
            away_probability,
            game["away_moneyline"]
        )
    ]:
        decimal_odds = american_to_decimal(
            float(moneyline)
        )

        implied_probability = 1 / decimal_odds

        # Expected net return per $1 staked
        ev = probability * decimal_odds - 1

        fair=game["fair_home"] if side=="home" else 1-game["fair_home"]
        consensus=game["market_consensus_home"] if side=="home" else 1-game["market_consensus_home"]
        status=str(game.get("player_data_status","sin diagnóstico"))
        warnings=[] if status=="ok" else [status]
        if abs(probability-consensus)>=.15:
            warnings.append("modelo y consenso difieren por 15 pp o más")
        if game.get("major_absences",0)>=2:
            warnings.append("varias bajas de alta participación")
        if game["downloaded_at"] < game["player_data_checked_utc"]:
            warnings.append("cuota anterior al cálculo")
        old_key=(game["event_id"],game["bookmaker"])
        old_price=previous.at[old_key,side+"_moneyline"] if previous is not None and old_key in previous.index else None
        rows.append({
            "previous_moneyline":old_price,
            "implied_movement":implied_probability-1/american_to_decimal(old_price) if old_price is not None else None,
            "game_id": game["GAME_ID"], "odds_as_of": game["downloaded_at"],
            "price_updated_at":game["last_update"],"predicted_at":game["player_data_checked_utc"],
            "report_at":game.get("player_report_at",""),"rotation_options":game.get("rotation_options",""),
            "injury_players":game.get("injury_players",""),"matchup_games":game.get("matchup_games",0),
            "diagnostic":" / ".join(warnings) or "ok","market_fair_probability":fair,
            "market_consensus":consensus,"edge_no_vig":probability-fair,"overround":game["booksum"]-1,
            "game_date": game.get(
                "GAME_DATE_prediction",
                game.get("GAME_DATE")
            ),
            "away_team": game["away_team"],
            "home_team": game["home_team"],
            "bookmaker": game["bookmaker_title"],
            "bet_team": (
                game["home_team"]
                if side == "home"
                else game["away_team"]
            ),
            "moneyline": moneyline,
            "model_probability": probability,
            "implied_probability": implied_probability,
            "edge": probability - implied_probability,
            "expected_value": ev
        })


results = pd.DataFrame(rows)

results = results.sort_values(
    "expected_value",
    ascending=False
).reset_index(drop=True)

OUTPUT_FILE.parent.mkdir(
    parents=True,
    exist_ok=True
)

results.to_csv(
    OUTPUT_FILE,
    index=False
)


snapshot([PREDICTIONS_FILE, ODDS_FILE, OUTPUT_FILE,BASE_DIR/"data/processed/upcoming_features.csv",
          BASE_DIR/"models/player_weights.json",BASE_DIR/"data/processed/upcoming_context.csv"])
print("\n=== MONEYLINE VALUE ANALYSIS ===")
print("Matched games:", merged[[
    "home_team", "away_team"
]].drop_duplicates().shape[0])

print("Total betting options:", len(results))

print(
    "Positive EV options:",
    (results["expected_value"] > 0).sum()
)

print("\n=== TOP 15 BY EXPECTED VALUE ===")

display = results.head(15).copy()

for column in [
    "model_probability",
    "implied_probability",
    "edge",
    "expected_value"
]:
    display[column] = (
        display[column] * 100
    ).round(2)

print(
    display[[
        "away_team",
        "home_team",
        "bookmaker",
        "bet_team",
        "moneyline",
        "model_probability",
        "implied_probability",
        "edge",
        "expected_value"
    ]].to_string(index=False)
)

print("\nSaved to:", OUTPUT_FILE)
