
from pathlib import Path
import subprocess
import sys
from datetime import datetime

BASE_DIR = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = BASE_DIR / "scripts"

SCRIPTS = [
    "download_current_season.py",
    "validate_current_season.py",
    "prepare_games.py",
    "recover_games.py",
    "build_features.py",
    "add_elo.py",
    "download_schedule.py",
    "build_upcoming_features.py",
    "predict_upcoming.py",
    "download_odds.py",
    "calculate_ev.py"
]

print("\n=== NBA PREDICTOR DAILY UPDATE ===")
print("Started:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

for script in SCRIPTS:
    script_path = SCRIPTS_DIR / script

    if not script_path.exists():
        print("\nMissing script:", script)
        sys.exit(1)

    print("\n" + "=" * 50)
    print("Running:", script)
    print("=" * 50, flush=True)

    result = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=BASE_DIR
    )

    if result.returncode != 0:
        print("\nFAILED:", script)
        print("Daily update stopped.")
        sys.exit(result.returncode)

    print("\nCompleted:", script)

print("\n=== DAILY UPDATE COMPLETE ===")
print("Finished:", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

print("\nResults:")
print("predictions/upcoming_predictions.csv")
print("predictions/moneyline_value.csv")
