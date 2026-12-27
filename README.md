# IPL champion prediction

[![Tests](https://github.com/Sumitsharma-2004/IPL-winnner-prediction/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Sumitsharma-2004/IPL-winnner-prediction/actions/workflows/tests.yml)

**Can a random forest pick the IPL champion more often than the league leader does?** Across 12 seasons, the model got one more first pick right. For a shortlist of three teams, league order worked better.

| How often did the selection include the champion? | Random forest | League order |
| --- | ---: | ---: |
| First pick | 5 / 12 | 4 / 12 |
| Top three | 9 / 12 | 12 / 12 |

![Champion rank by season, comparing the model with league standings](champion-rank.png)

[Season-by-season predictions](backtest.csv) · [Model notebook](second.ipynb) · [2024 match analysis](main.ipynb)

## How the backtest works

```mermaid
flowchart TD
    A[Validate season standings] --> B[Hold out one season]
    B --> C[Train on earlier seasons]
    C --> D[Rank held-out teams by model score]
    B --> E[Rank the same teams by league finish]
    D --> F[Compare both rankings with the champion]
    E --> F
    F --> G[Save picks and count top-one and top-three hits]
```

For example, the 2016 model trained on 2008–2015. It put Sunrisers Hyderabad first, while the team finished third in the league table. [Inspect the scoring code](evaluate.py) and [all 12 picks](backtest.csv).

## Evaluation design

- Each row of [the labelled standings](updated_points_table.csv) represents a team in one season. The data covers 136 team records across 2008–2023. Team names follow the supplied file, including renamed franchises.
- The first fit uses 2008–2011. The model ranks **every team in 2012** by its champion score. Each later fit adds a season of history and predicts the next full season through 2023.
- The random forest uses wins, losses, no-results and net run rate. League rank breaks ties. Neither team identity nor champion labels enter the feature set.
- The baseline picks teams in league order. Both methods use the same seasons, the same teams and the same number of picks.

These are **end-of-league-stage** selections. The model needs standings for the season it ranks. Twelve seasons give little evidence of a lasting advantage. The scores are useful for ranking and have not been calibrated as title probabilities.

### Why replace the old 85% result?

The earlier random split scored 22 of 26 individual team rows correctly. Predicting that every team would lose would have scored 21 of 26. The split also put teams from the same season on both sides. Picking one team per unseen season makes the result easier to interpret.

## A separate look at 2024

The [match log](ipl2024%20Matches.csv) contains 74 fixtures, including three abandoned games. The toss winner won 31 of the 71 decided games (43.7%). The notebook calculates that denominator from the data and compares wins and player awards. These fixtures are separate from the champion backtest.

## Reproduce the results

Use Python 3.12 from the project root. Activate a virtual environment before installing the dependencies.

```bash
python -m venv .venv
# macOS or Linux
source .venv/bin/activate
# Windows PowerShell users can run .\.venv\Scripts\Activate.ps1 instead
python -m pip install -r requirements.txt
python evaluate.py
python -m unittest -v
jupyter notebook
```

[The evaluation script](evaluate.py) runs without Jupyter. The tests compare a fresh fit with the saved picks, check season boundaries and reject inconsistent rows. The model uses 200 trees with seed 42. [The original points table](points_table.csv) is retained for reference.

Sumit Sharma · Educational project for non-commercial use
