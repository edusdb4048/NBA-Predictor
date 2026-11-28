# NBA Predictor

A Windows desktop application for estimating NBA home-win probabilities and comparing them with bookmaker moneylines. The Tkinter interface runs a file-based Python pipeline. Each stage can also run from PowerShell.

## Architecture

| Stage | Entry points in `scripts/` | Local artifacts |
| --- | --- | --- |
| Game history | `download_games.py` retrieves NBA regular-season team logs. `prepare_games.py` pairs the team rows and `recover_games.py` handles games without a standard home matchup. | Raw season files in `data/raw/` and game tables in `data/processed/` |
| Features and training | `build_features.py` computes rolling team statistics and rest. `add_elo.py` adds team ratings. `train_models.py` fits logistic regression and XGBoost pipelines. | Model files and feature ordering in `models/` |
| Pregame predictions | `download_schedule.py`, `build_upcoming_features.py` and `predict_upcoming.py` turn scheduled matchups into win probabilities. Supporting modules handle team and player context. `official_report.py` reads the NBA injury-report PDF and caches it locally. | `predictions/upcoming_predictions.csv` |
| Market comparison | `download_odds.py` requests US head-to-head prices from The Odds API. `calculate_ev.py` compares prices with model probabilities. | `data/processed/nba_moneyline_odds.csv` and `predictions/moneyline_value.csv` |

## Windows setup

Run these commands from the repository root with Python 3.11 and Tkinter available. The dependency pins match the project's local Python 3.11 environment.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
```

For a fresh checkout, copy the example once and set `ODDS_API_KEY` in the local file to your own The Odds API key. The odds scripts also accept this variable from the process environment.

```powershell
Copy-Item .env.example .env
```

## First run

Build the historical inputs and fit the models before running a daily update. The downloader requests four regular seasons, from 2022-23 through 2025-26. Check its output for a saved file for each season, as it can continue after a download error.

```powershell
$python = '.\.venv\Scripts\python.exe'
foreach ($stage in 'download_games','prepare_games','recover_games','build_features','add_elo','train_models') {
    & $python "scripts\$stage.py"
    if ($LASTEXITCODE -ne 0) { throw "Stage failed: $stage" }
}
```

## Daily use

Start the desktop interface with `.\Iniciar-NBA.cmd`. To refresh from PowerShell, run the command below. It downloads and validates current-season data, rebuilds features, predicts upcoming games and refreshes the moneyline comparison. It stops at the first failed stage. The market stage needs an API key, available games and provider quota.

```powershell
.\.venv\Scripts\python.exe scripts\daily_update.py
```

## Evaluation and verification

The training script fits on 2022-23 through 2024-25, checks chronological separation and evaluates on 2025-26. It reports accuracy, log loss, Brier score and ROC AUC. Local datasets, fitted models and prediction exports are excluded from version control.

The publication review checked Python syntax, dependency pins and script paths. A fresh installation, desktop launch and end-to-end run against live providers remain unverified.
