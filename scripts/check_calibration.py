
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parent.parent

FILE = BASE_DIR / "predictions" / "backtest_predictions.csv"

df = pd.read_csv(FILE)

models = {
    "Logistic Regression": "logistic_probability",
    "XGBoost": "xgboost_probability",
    "Elo": "elo_probability"
}

print("\n=== PREDICTION CALIBRATION ===")

for name, column in models.items():
    print(f"\n=== {name} ===")

    data = df[["home_win", column]].copy()

    data["confidence"] = np.maximum(
        data[column],
        1 - data[column]
    )

    data["predicted_win"] = (
        data[column] >= 0.5
    ).astype(int)

    data["correct"] = (
        data["predicted_win"] == data["home_win"]
    ).astype(int)

    bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.000001]

    data["range"] = pd.cut(
        data["confidence"],
        bins=bins,
        right=False
    )

    summary = data.groupby(
        "range", observed=True
    ).agg(
        games=("correct", "size"),
        avg_confidence=("confidence", "mean"),
        actual_accuracy=("correct", "mean")
    )

    print(summary.round(3).to_string())

    print(
        "\nPredictions above 80% confidence:",
        (data["confidence"] >= 0.8).sum()
    )
