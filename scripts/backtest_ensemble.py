
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    log_loss,
    brier_score_loss,
    roc_auc_score
)


BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    BASE_DIR / "predictions" / "backtest_predictions.csv"
)

OUTPUT_FILE = (
    BASE_DIR / "predictions" / "ensemble_backtest.csv"
)


# Load historical predictions
df = pd.read_csv(INPUT_FILE)

required = [
    "home_win",
    "logistic_probability",
    "xgboost_probability",
    "elo_probability"
]

if df[required].isna().any().any():
    raise ValueError("Missing prediction values")


# Combine Logistic Regression and XGBoost
df["ensemble_probability"] = (
    df["logistic_probability"] +
    df["xgboost_probability"]
) / 2


# Evaluate each model
def evaluate(name, probabilities):
    actual = df["home_win"]
    predicted = (probabilities >= 0.5).astype(int)

    accuracy = accuracy_score(actual, predicted)
    loss = log_loss(actual, probabilities)
    brier = brier_score_loss(actual, probabilities)
    auc = roc_auc_score(actual, probabilities)

    print(
        f"{name:<20}"
        f"{accuracy:>10.4f}"
        f"{loss:>12.4f}"
        f"{brier:>12.4f}"
        f"{auc:>10.4f}"
    )


print("\n=== 2025-26 BACKTEST ===")
print("Games evaluated:", len(df))

print(
    f"\n{'Model':<20}"
    f"{'Accuracy':>10}"
    f"{'Log Loss':>12}"
    f"{'Brier':>12}"
    f"{'ROC AUC':>10}"
)

print("-" * 64)

evaluate(
    "Logistic Regression",
    df["logistic_probability"]
)

evaluate(
    "XGBoost",
    df["xgboost_probability"]
)

evaluate(
    "Elo",
    df["elo_probability"]
)

evaluate(
    "50/50 Ensemble",
    df["ensemble_probability"]
)


# Agreement between models
logistic_pick = (
    df["logistic_probability"] >= 0.5
).astype(int)

xgboost_pick = (
    df["xgboost_probability"] >= 0.5
).astype(int)

df["models_agree"] = (
    logistic_pick == xgboost_pick
)

df["ensemble_pick"] = (
    df["ensemble_probability"] >= 0.5
).astype(int)

df["ensemble_correct"] = (
    df["ensemble_pick"] == df["home_win"]
)


print("\n=== MODEL AGREEMENT ===")

for agree in [True, False]:
    subset = df[df["models_agree"] == agree]

    if len(subset) == 0:
        continue

    accuracy = subset["ensemble_correct"].mean()

    label = "Agree" if agree else "Disagree"

    print(
        f"{label}: {len(subset)} games, "
        f"ensemble accuracy: {accuracy:.2%}"
    )


# Accuracy by prediction confidence
df["ensemble_confidence"] = df[
    "ensemble_probability"
].apply(
    lambda p: max(p, 1 - p)
)

print("\n=== CONFIDENCE BREAKDOWN ===")

for lower, upper in [
    (0.50, 0.60),
    (0.60, 0.70),
    (0.70, 0.80),
    (0.80, 0.90),
    (0.90, 1.01)
]:
    subset = df[
        (df["ensemble_confidence"] >= lower) &
        (df["ensemble_confidence"] < upper)
    ]

    if len(subset) == 0:
        continue

    print(
        f"{lower:.0%}-{min(upper, 1):.0%}: "
        f"{len(subset)} games, "
        f"accuracy: {subset['ensemble_correct'].mean():.2%}, "
        f"avg confidence: {subset['ensemble_confidence'].mean():.2%}"
    )


df.to_csv(OUTPUT_FILE, index=False)

print("\nSaved to:", OUTPUT_FILE)
