
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
from player_context import player_context

BASE_DIR = Path(__file__).resolve().parent.parent

FEATURES_FILE = (
    BASE_DIR / "data" / "processed" / "upcoming_features.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "predictions" / "upcoming_predictions.csv"
)

LOGISTIC_FILE = BASE_DIR / "models" / "logistic_model.pkl"
XGBOOST_FILE = BASE_DIR / "models" / "xgboost_model.pkl"
COLUMNS_FILE = BASE_DIR / "models" / "feature_columns.pkl"

# Load trained models
logistic = joblib.load(LOGISTIC_FILE)
xgboost = joblib.load(XGBOOST_FILE)
feature_columns = joblib.load(COLUMNS_FILE)

# Load upcoming game features
games = pd.read_csv(FEATURES_FILE, dtype={"GAME_ID": str})

X = games[feature_columns].copy()

if X.isna().any().any():
    raise ValueError("Missing values in prediction features")

# Find the class representing a home-team win
def home_win_probability(model, features):
    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError("Model does not contain home-win class 1")

    index = classes.index(1)

    return model.predict_proba(features)[:, index]

# Predict probability that the home team wins
games["logistic_home_probability"] = (
    home_win_probability(logistic, X)
)

games["xgboost_home_probability"] = (
    home_win_probability(xgboost, X)
)

games["elo_home_probability"] = (
    games["elo_home_probability"]
)

# Simple average of the two machine-learning models
games["ensemble_home_probability"] = (
    games["logistic_home_probability"]
    + games["xgboost_home_probability"]
) / 2

# Keep the independently evaluated challenger visible for prospective comparison.
from team_context import build
candidate_file = BASE_DIR / "models/team_context.pkl"
games["team_candidate_home_probability"] = np.nan
games["team_candidate_status"] = "sin candidato evaluado"
games["team_home_probability"] = games["ensemble_home_probability"]
if candidate_file.exists():
    candidate = joblib.load(candidate_file)
    prepared = build(games)
    prepared.to_csv(BASE_DIR / "data/processed/upcoming_context.csv", index=False)
    eligible = prepared.GAME_DATE > pd.Timestamp(candidate["trained_through"])
    if eligible.any():
        values = candidate["model"].predict_proba(prepared.loc[eligible, candidate["columns"]])[:, 1]
        games.loc[eligible, "team_candidate_home_probability"] = values
        games.loc[eligible, "team_candidate_status"] = "solo evaluación: " + candidate["name"]
        if candidate["active"]:
            games.loc[eligible,"team_home_probability"] = values
            games.loc[eligible,"team_candidate_status"] = "activo: " + candidate["name"]

context = player_context(games, FEATURES_FILE.with_name("upcoming_games.csv"))
games = games.join(context)

# Determine the predicted winner
games["predicted_winner"] = np.where(
    games["adjusted_home_probability"] >= 0.5,
    games["home_team"],
    games["away_team"]
)

# Confidence in the selected winner
games["winner_probability"] = np.maximum(
    games["adjusted_home_probability"],
    1 - games["adjusted_home_probability"]
)

# Agreement between models
games["models_agree"] = (
    (games["logistic_home_probability"] >= 0.5)
    ==
    (games["xgboost_home_probability"] >= 0.5)
)

# Convert schedule time from UTC to Central Time
games["GAME_DATE"] = pd.to_datetime(
    games["GAME_DATE"], utc=True
)

games["game_time_central"] = (
    games["GAME_DATE"]
    .dt.tz_convert("America/Monterrey")
    .dt.strftime("%Y-%m-%d %I:%M %p")
)

# Sort by scheduled tipoff
games = games.sort_values("GAME_DATE")

output_columns = [
    "GAME_ID",
    "GAME_DATE",
    "game_time_central",
    "away_team",
    "home_team",
    "logistic_home_probability",
    "xgboost_home_probability",
    "elo_home_probability",
    "ensemble_home_probability",
    "team_home_probability",
    "team_candidate_home_probability",
    "team_candidate_status",
    *context.columns,
    "predicted_winner",
    "winner_probability",
    "models_agree"
]

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

games[output_columns].to_csv(
    OUTPUT_FILE,
    index=False
)

# Print predictions
print("\n=== UPCOMING NBA PREDICTIONS ===")
print("Games predicted:", len(games))
print("Models: Logistic Regression + XGBoost")
print("Ensemble: 50% Logistic + 50% XGBoost")

print("\n=== NEXT 15 GAMES ===")

for _, game in games.head(15).iterrows():
    matchup = (
        f"{game['away_team']} @ {game['home_team']}"
    )

    winner = game["predicted_winner"]
    confidence = game["winner_probability"] * 100

    agreement = (
        "YES" if game["models_agree"] else "NO"
    )

    print(
        f"{game['game_time_central']} | "
        f"{matchup:11} | "
        f"Winner: {winner:3} | "
        f"Probability: {confidence:5.1f}% | "
        f"Agree: {agreement}"
    )

print("\n=== PREDICTION SUMMARY ===")
print(
    "Models agree:",
    int(games["models_agree"].sum()),
    "of",
    len(games)
)

print(
    "Predictions above 70%:",
    int((games["winner_probability"] >= 0.70).sum())
)

print(
    "Predictions above 80%:",
    int((games["winner_probability"] >= 0.80).sum())
)

print("\nSaved to:", OUTPUT_FILE)
