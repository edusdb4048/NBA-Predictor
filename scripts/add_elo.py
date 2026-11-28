
from pathlib import Path
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "processed"

INPUT_FILE = DATA_DIR / "model_features.csv"
RECOVERED_FILE = DATA_DIR / "recovered_games.csv"
OUTPUT_FILE = DATA_DIR / "model_features_elo.csv"

START_ELO = 1500
K_FACTOR = 20
HOME_ADVANTAGE = 65
SEASON_REGRESSION = 0.75

games = pd.read_csv(INPUT_FILE, dtype={"GAME_ID": str})
recovered = pd.read_csv(RECOVERED_FILE, dtype={"GAME_ID": str})

games["GAME_DATE"] = pd.to_datetime(games["GAME_DATE"])
recovered["GAME_DATE"] = pd.to_datetime(recovered["GAME_DATE"])

# Regular games with known home/away teams
regular = games[[
    "SEASON", "GAME_ID", "GAME_DATE",
    "home_team_id", "away_team_id", "home_win"
]].copy()

regular = regular.rename(columns={
    "home_team_id": "team1",
    "away_team_id": "team2",
    "home_win": "team1_win"
})

regular["home_advantage"] = HOME_ADVANTAGE
regular["known_home"] = True

# Recovered games: no home advantage assumed
extra = recovered.sort_values(
    ["SEASON", "GAME_ID", "TEAM_ID"]
).copy()

extra["team_number"] = extra.groupby(
    ["SEASON", "GAME_ID"]
).cumcount()

first = extra[extra["team_number"] == 0].copy()
second = extra[extra["team_number"] == 1].copy()

neutral = first[[
    "SEASON", "GAME_ID", "GAME_DATE", "TEAM_ID", "WL"
]].merge(
    second[["SEASON", "GAME_ID", "TEAM_ID"]],
    on=["SEASON", "GAME_ID"],
    suffixes=("_1", "_2"),
    validate="one_to_one"
)

neutral = neutral.rename(columns={
    "TEAM_ID_1": "team1",
    "TEAM_ID_2": "team2"
})

neutral["team1_win"] = (neutral["WL"] == "W").astype(int)
neutral["home_advantage"] = 0
neutral["known_home"] = False

neutral = neutral[regular.columns]

# Combine all games for Elo calculations
history = pd.concat(
    [regular, neutral],
    ignore_index=True
)

history = history.sort_values(
    ["GAME_DATE", "GAME_ID"]
).reset_index(drop=True)

ratings = {}
previous_season = None
results = []

# Process games in daily batches
for game_date, daily_games in history.groupby(
    "GAME_DATE", sort=True
):
    season = daily_games.iloc[0]["SEASON"]

    if previous_season is not None and season != previous_season:
        for team_id in ratings:
            ratings[team_id] = (
                START_ELO +
                SEASON_REGRESSION *
                (ratings[team_id] - START_ELO)
            )

    previous_season = season

    # Calculate predictions before updating any ratings
    daily_updates = {}

    for _, game in daily_games.iterrows():
        team1 = game["team1"]
        team2 = game["team2"]

        if team1 not in ratings:
            ratings[team1] = START_ELO

        if team2 not in ratings:
            ratings[team2] = START_ELO

        elo1 = ratings[team1]
        elo2 = ratings[team2]

        difference = (
            elo1 + game["home_advantage"] - elo2
        )

        expected = 1 / (
            1 + 10 ** (-difference / 400)
        )

        results.append({
            "SEASON": game["SEASON"],
            "GAME_ID": game["GAME_ID"],
            "home_elo": elo1,
            "away_elo": elo2,
            "elo_difference": difference,
            "elo_home_probability": expected,
            "known_home": game["known_home"]
        })

        change = K_FACTOR * (
            game["team1_win"] - expected
        )

        daily_updates[team1] = (
            daily_updates.get(team1, 0) + change
        )

        daily_updates[team2] = (
            daily_updates.get(team2, 0) - change
        )

    # Apply updates only after all games are predicted
    for team_id, change in daily_updates.items():
        ratings[team_id] += change

# Save the latest Elo rating for each team
team_mapping = pd.concat([
    games[["home_team_id", "home_team"]].rename(
        columns={
            "home_team_id": "TEAM_ID",
            "home_team": "TEAM"
        }
    ),
    games[["away_team_id", "away_team"]].rename(
        columns={
            "away_team_id": "TEAM_ID",
            "away_team": "TEAM"
        }
    )
], ignore_index=True).drop_duplicates()

current_elo = pd.DataFrame([
    {
        "TEAM_ID": team_id,
        "ELO": rating
    }
    for team_id, rating in ratings.items()
])

current_elo = current_elo.merge(
    team_mapping,
    on="TEAM_ID",
    how="left",
    validate="one_to_one"
)

current_elo = current_elo[
    ["TEAM", "TEAM_ID", "ELO"]
].sort_values("ELO", ascending=False)

elo_output = BASE_DIR / "data" / "processed" / "current_elo_ratings.csv"

current_elo.to_csv(elo_output, index=False)

print("\n=== CURRENT ELO RATINGS ===")
print(current_elo.to_string(index=False))
print("\nTotal teams:", len(current_elo))
print("Saved to:", elo_output)

elo_df = pd.DataFrame(results)

# Keep only games with known home/away assignments
elo_df = elo_df[elo_df["known_home"]].drop(
    columns=["known_home"]
)

games = games.merge(
    elo_df,
    on=["SEASON", "GAME_ID"],
    how="left",
    validate="one_to_one"
)

games = games.sort_values(
    ["GAME_DATE", "GAME_ID"]
).reset_index(drop=True)

games.to_csv(OUTPUT_FILE, index=False)

print("\n=== UPDATED ELO COMPLETE ===")
print("Games processed for Elo:", len(history))
print("Training games:", len(games))
print("Total columns:", len(games.columns))
print("Missing Elo values:", games["home_elo"].isna().sum())

print("\nSaved to:", OUTPUT_FILE)
