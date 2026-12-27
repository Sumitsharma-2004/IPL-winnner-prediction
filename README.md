# IPL match analysis and champion classification

Can a team's performance in the league stage help identify the eventual IPL champion? I explored match results in one notebook and trained a random forest on historical team standings in another.

| Notebook | Input | What to look for |
| --- | --- | --- |
| [Match analysis](main.ipynb) | [2024 match results](ipl2024%20Matches.csv) | Team wins, player-of-the-match awards and how often the toss winner won the match |
| [Champion classification](second.ipynb) | [Team standings](updated_points_table.csv) | Model training, evaluation, feature importance and a sample prediction |

## What the classifier predicts

Each row represents a team in a season. The model takes four inputs — wins, losses, no-results and net run rate. It predicts whether that row belongs to the champion (`winner_flag = 1`) or another team (`0`).

The example at the end of the notebook uses Kolkata's 2024 record. A prediction of `1` means the model classified those statistics as a champion's record. This example does not forecast a future season.

## Reading the results

The saved notebook reports **85% accuracy across 26 test rows**. Only five of those rows were champions.

| Test result | Correct predictions |
| --- | ---: |
| Non-champions | 20 of 21 |
| Champions | 2 of 5 |
| All teams | 22 of 26 |

Always predicting “non-champion” would get 21 of 26 rows right. The random forest got one additional row right and identified two champions. This is why champion recall (40%) matters alongside overall accuracy.

The notebook splits individual rows into training and test sets, so teams from one season can appear on both sides. A stronger evaluation would train on earlier seasons, hold out a complete season, and check whether the highest-ranked team won. That evaluation is future work.

## Run locally

From the repository root, create a Python environment.

```bash
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS or Linux.

```bash
python -m pip install -r requirements.txt
jupyter notebook
```

Open either notebook and run the cells in order. Use [requirements.txt](requirements.txt) for both notebooks. The training split uses a fixed seed, but the random forest does not, so a fresh run can produce different results.

## Author

Sumit Sharma · Educational project for non-commercial use.
