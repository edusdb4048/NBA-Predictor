
from pathlib import Path
import pandas as pd
import numpy as np
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss,
    roc_auc_score
)

from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "data" / "processed" / "model_features_elo.csv"
MODEL_DIR = BASE_DIR / "models"
PRED_DIR = BASE_DIR / "predictions"

MODEL_DIR.mkdir(exist_ok=True)
PRED_DIR.mkdir(exist_ok=True)

# Load historical data
df = pd.read_csv(INPUT_FILE)
df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

# Features available before tipoff
features = [
    "home_win_pct_last5",
    "away_win_pct_last5",
    "home_points_scored_last5",
    "away_points_scored_last5",
    "home_points_allowed_last5",
    "away_points_allowed_last5",
    "home_point_diff_last5",
    "away_point_diff_last5",
    "home_rest_days",
    "away_rest_days",
    "home_elo",
    "away_elo",
    "elo_difference",
    "elo_home_probability"
]

# Chronological season split
# Train only on seasons before the test season
training_seasons = ["2022-23", "2023-24", "2024-25"]
testing_season = "2025-26"

train = df[df["SEASON"].isin(training_seasons)].copy()
test = df[df["SEASON"] == testing_season].copy()

# Verify that the split is chronological
assert train["GAME_DATE"].max() < test["GAME_DATE"].min(), \
    "Training data overlaps the test period."

X_train = train[features]
y_train = train["home_win"]

X_test = test[features]
y_test = test["home_win"]

print("\n=== TRAINING DATA ===")
print("Training games:", len(train))
print("Testing games:", len(test))

# Logistic regression
logistic = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(max_iter=2000))
])

logistic.fit(X_train, y_train)

# XGBoost
xgboost = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("model", XGBClassifier(
        n_estimators=300,
        max_depth=3,
        learning_rate=0.03,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    ))
])

xgboost.fit(X_train, y_train)

# Evaluate predictions
def evaluate(name, model):
    probabilities = model.predict_proba(X_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(y_test, predictions)
    loss = log_loss(y_test, probabilities)
    brier = brier_score_loss(y_test, probabilities)
    auc = roc_auc_score(y_test, probabilities)

    print(f"\n=== {name} ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Log loss: {loss:.4f}")
    print(f"Brier score: {brier:.4f}")
    print(f"ROC AUC: {auc:.4f}")

    return probabilities

logistic_probs = evaluate("LOGISTIC REGRESSION", logistic)
xgboost_probs = evaluate("XGBOOST", xgboost)

# Elo baseline
elo_probs = test["elo_home_probability"].to_numpy()
elo_predictions = (elo_probs >= 0.5).astype(int)

print("\n=== ELO BASELINE ===")
print(f"Accuracy: {accuracy_score(y_test, elo_predictions):.4f}")
print(f"Log loss: {log_loss(y_test, elo_probs):.4f}")
print(f"Brier score: {brier_score_loss(y_test, elo_probs):.4f}")
print(f"ROC AUC: {roc_auc_score(y_test, elo_probs):.4f}")

# Save trained models
joblib.dump(logistic, MODEL_DIR / "logistic_model.pkl")
joblib.dump(xgboost, MODEL_DIR / "xgboost_model.pkl")
joblib.dump(features, MODEL_DIR / "feature_columns.pkl")

# Save test predictions
results = test[[
    "GAME_DATE", "home_team", "away_team", "home_win"
]].copy()

results["logistic_probability"] = logistic_probs
results["xgboost_probability"] = xgboost_probs
results["elo_probability"] = elo_probs

results.to_csv(
    PRED_DIR / "backtest_predictions.csv",
    index=False
)

print("\nModels saved successfully!")
print("Predictions saved to predictions/backtest_predictions.csv")
