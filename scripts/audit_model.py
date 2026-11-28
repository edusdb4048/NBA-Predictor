
from pathlib import Path
from datetime import datetime
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "processed" / "model_features_elo.csv"
MODEL_DIR = BASE_DIR / "models"

df = pd.read_csv(DATA_FILE)
df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

print("\n=== MODEL AUDIT ===")

print("\nDataset seasons:")
print(df.groupby("SEASON").size().to_string())

print("\nCurrent-season date range:")
current = df[df["SEASON"] == "2026-27"]

if current.empty:
    print("No current-season games found.")
else:
    print("First:", current["GAME_DATE"].min().date())
    print("Last:", current["GAME_DATE"].max().date())
    print("Games:", len(current))

print("\nSaved model timestamps:")

for filename in [
    "logistic_model.pkl",
    "xgboost_model.pkl",
    "feature_columns.pkl"
]:
    path = MODEL_DIR / filename

    if path.exists():
        modified = datetime.fromtimestamp(
            path.stat().st_mtime
        )
        print(filename, ":", modified)
    else:
        print(filename, ": MISSING")

features = joblib.load(
    MODEL_DIR / "feature_columns.pkl"
)

print("\nModel features:")
for feature in features:
    print("-", feature)

print("\nMissing feature values in current season:")

if not current.empty:
    print(current[features].isna().sum().to_string())

print("\nAudit complete.")
