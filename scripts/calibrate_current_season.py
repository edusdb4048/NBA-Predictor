
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent

file = BASE_DIR / "predictions" / "current_season_evaluation.csv"
df = pd.read_csv(file)

models = {
    "Logistic Regression": "logistic_probability",
    "XGBoost": "xgboost_probability",
    "Elo": "elo_probability"
}

bins = [0.5, 0.6, 0.7, 0.8, 0.9, 1.000001]
labels = ["50-60%", "60-70%", "70-80%", "80-90%", "90-100%"]

print("\n=== CURRENT SEASON CALIBRATION ===")
print("Games evaluated:", len(df))

for name, column in models.items():
    confidence = df[column].where(
        df[column] >= 0.5,
        1 - df[column]
    )

    correct = (
        (df[column] >= 0.5).astype(int)
        == df["home_win"].astype(int)
    ).astype(int)

    results = pd.DataFrame({
        "confidence": confidence,
        "correct": correct
    })

    results["range"] = pd.cut(
        results["confidence"],
        bins=bins,
        labels=labels,
        right=False
    )

    summary = results.groupby(
        "range", observed=False
    ).agg(
        games=("correct", "size"),
        avg_confidence=("confidence", "mean"),
        actual_accuracy=("correct", "mean")
    )

    print(f"\n=== {name.upper()} ===")
    print(summary.round(3).to_string())

    high = results[results["confidence"] >= 0.8]

    print("\nPredictions above 80% confidence:", len(high))

    if len(high) > 0:
        print("Accuracy above 80%:", round(high["correct"].mean(), 4))
