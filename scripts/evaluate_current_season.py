
from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss,
    roc_auc_score
)


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "data" / "processed" / "model_features_elo.csv"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "predictions"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Load data and models
df = pd.read_csv(DATA_FILE)

current = df[df["SEASON"] == "2026-27"].copy()

features = joblib.load(
    MODEL_DIR / "feature_columns.pkl"
)

logistic = joblib.load(
    MODEL_DIR / "logistic_model.pkl"
)

xgboost = joblib.load(
    MODEL_DIR / "xgboost_model.pkl"
)


# Validate data
if current.empty:
    raise ValueError("No 2026-27 games found.")

missing_columns = [
    col for col in features
    if col not in current.columns
]

if missing_columns:
    raise ValueError(
        f"Missing features: {missing_columns}"
    )

if current[features].isna().any().any():
    raise ValueError("Missing model feature values.")


# Generate predictions
X = current[features]
y = current["home_win"].astype(int)

current["logistic_probability"] = (
    logistic.predict_proba(X)[:, 1]
)

current["xgboost_probability"] = (
    xgboost.predict_proba(X)[:, 1]
)

current["elo_probability"] = (
    current["elo_home_probability"]
)

current["ensemble_probability"] = (
    current["logistic_probability"] +
    current["xgboost_probability"]
) / 2


# Evaluate all four approaches
print("\n=== 2026-27 MODEL EVALUATION ===")
print("Games evaluated:", len(current))

print(
    f"\n{'Model':<22}"
    f"{'Accuracy':>10}"
    f"{'Log Loss':>12}"
    f"{'Brier':>12}"
    f"{'ROC AUC':>10}"
)

print("-" * 66)

for name, column in [
    ("Logistic Regression", "logistic_probability"),
    ("XGBoost", "xgboost_probability"),
    ("Elo Baseline", "elo_probability"),
    ("50/50 Ensemble", "ensemble_probability")
]:
    probability = current[column].clip(
        0.000001, 0.999999
    )

    prediction = (
        probability >= 0.5
    ).astype(int)

    accuracy = accuracy_score(
        y, prediction
    )

    loss = log_loss(
        y, probability
    )

    brier = brier_score_loss(
        y, probability
    )

    if y.nunique() == 2:
        auc = roc_auc_score(
            y, probability
        )
    else:
        auc = float("nan")

    print(
        f"{name:<22}"
        f"{accuracy:>10.4f}"
        f"{loss:>12.4f}"
        f"{brier:>12.4f}"
        f"{auc:>10.4f}"
    )


# Model agreement
logistic_pick = (
    current["logistic_probability"] >= 0.5
)

xgboost_pick = (
    current["xgboost_probability"] >= 0.5
)

current["models_agree"] = (
    logistic_pick == xgboost_pick
)

current["ensemble_pick"] = (
    current["ensemble_probability"] >= 0.5
).astype(int)

current["ensemble_correct"] = (
    current["ensemble_pick"] == y
)

print("\n=== ENSEMBLE AGREEMENT ===")

for agree in [True, False]:
    subset = current[
        current["models_agree"] == agree
    ]

    if len(subset) == 0:
        continue

    label = "Agree" if agree else "Disagree"

    print(
        f"{label}: {len(subset)} games, "
        f"accuracy: "
        f"{subset['ensemble_correct'].mean():.2%}"
    )


# Save results
output_columns = [
    "GAME_DATE",
    "home_team",
    "away_team",
    "home_win",
    "logistic_probability",
    "xgboost_probability",
    "elo_probability",
    "ensemble_probability",
    "models_agree",
    "ensemble_correct"
]

output_file = (
    OUTPUT_DIR / "current_season_evaluation.csv"
)

current[output_columns].to_csv(
    output_file,
    index=False
)

print("\nPredictions saved to:", output_file)
