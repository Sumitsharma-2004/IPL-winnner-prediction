"""Evaluate one champion pick per season, using only earlier years to train."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

ROOT = Path(__file__).resolve().parent
FEATURES = ["matcheswon", "matcheslost", "noresult", "nrr"]
HISTORY = 4


def load_standings(path=ROOT / "updated_points_table.csv"):
    frame = pd.read_csv(path)
    validate(frame)
    return frame.sort_values(["season", "rank"]).reset_index(drop=True)


def validate(frame):
    numbers = ["season", "rank", "matchesplayed", "winner_flag", *FEATURES]
    required = set(numbers + ["name"])
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    if frame.empty or frame.name.fillna("").str.strip().eq("").any():
        raise ValueError("Expected a team name for each row")
    for column in numbers:
        values = frame[column]
        if not pd.api.types.is_numeric_dtype(values) or not np.isfinite(values).all():
            raise ValueError(f"Invalid numbers in {column}")
        if column != "nrr" and ((values % 1 != 0) | (values < 0)).any():
            raise ValueError(f"Expected non-negative integers in {column}")
    if frame.duplicated(["season", "name"]).any():
        raise ValueError("Duplicate team in a season")
    if not frame.winner_flag.isin([0, 1]).all():
        raise ValueError("Expected binary champion labels")
    played = frame.matcheswon + frame.matcheslost + frame.noresult
    if not played.eq(frame.matchesplayed).all():
        raise ValueError("Inconsistent match totals")
    for season, teams in frame.groupby("season"):
        if len(teams) < 3 or sorted(teams["rank"]) != list(range(1, len(teams) + 1)):
            raise ValueError(f"Invalid league ranks for {season}")
        if teams.winner_flag.sum() != 1:
            raise ValueError(f"Expected exactly one champion in {season}")


def season_splits(frame):
    """Keep entire seasons together, including teams that no longer compete."""
    seasons = sorted(frame.season.unique())
    if len(seasons) <= HISTORY:
        raise ValueError(f"Need at least {HISTORY + 1} seasons")
    for year in seasons[HISTORY:]:
        yield frame.loc[frame.season < year], frame.loc[frame.season == year]


def rank_teams(train, standings):
    model = RandomForestClassifier(n_estimators=200, min_samples_split=3, random_state=42)
    model.fit(train[FEATURES], train.winner_flag)
    scores = model.predict_proba(standings[FEATURES])[:, 1]
    # A tied score favours the higher league finish. Labels never break ties.
    return standings.assign(score=scores).sort_values(["score", "rank"], ascending=[False, True])


def backtest(frame):
    validate(frame)
    rows = []
    for train, test in season_splits(frame.sort_values(["season", "rank"])):
        ranked = rank_teams(train, test)
        champion = ranked.loc[ranked.winner_flag == 1].iloc[0]
        rows.append({
            "season": int(test.season.iloc[0]),
            "trained_through": int(train.season.max()),
            "model_pick": ranked.name.iloc[0],
            "league_leader": test.name.iloc[0],
            "champion": champion["name"],
            "model_rank": ranked.winner_flag.tolist().index(1) + 1,
            "league_rank": int(champion["rank"]),
        })
    return pd.DataFrame(rows)


def compare(results):
    return pd.DataFrame({
        method: [int(results[key].le(k).sum()) for k in (1, 3)]
        for method, key in [("Random forest", "model_rank"), ("League order", "league_rank")]
    }, index=["First pick", "Top three"])


def completed_matches(path=ROOT / "ipl2024 Matches.csv"):
    matches = pd.read_csv(path).replace("Banglore", "Bengaluru")
    decided = matches.loc[matches.winner != "Abandoned"].copy()
    for column in ("winner", "toss_winner"):
        if not (decided[column].eq(decided.team1) | decided[column].eq(decided.team2)).all():
            raise ValueError(f"Unknown {column} in a completed match")
    return decided.assign(toss_won_match=decided.toss_winner.eq(decided.winner))


if __name__ == "__main__":
    results = backtest(load_standings())
    print(results.to_string(index=False))
    print(f"\nSeasons with the champion in each selection (out of {len(results)})")
    print(compare(results))
    matches = completed_matches()
    print(f"\nToss winners won {matches.toss_won_match.sum()} of {len(matches)} decided matches.")
