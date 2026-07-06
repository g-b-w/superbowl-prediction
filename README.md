# NFL Super Bowl Winner Prediction

*Team project — Grant Bartow-Winstel, Christine Bethke, Dinesh Bhattarai*

Can a team's historical performance, Elo ratings, and betting market data predict Super Bowl outcomes better than the betting market itself?

## Overview

This project builds a prediction pipeline for NFL games using ~30+ years of historical scores, betting lines (spreads and over/unders), and team-level Elo ratings, with the goal of modeling Super Bowl winner probability. The team combined traditional performance stats with market based signals (point spreads, over/under lines) and engineered features like Elo rating differential, divisional matchup flags, and rolling scoring averages.

**My contribution:** I worked across multiple stages of this project, including data preprocessing, feature engineering (including the Elo rating and spread/over-under logic in the R script below), and contributing to the modeling and analysis discussion as a team.

## Data

- **Source:** [NFL Scores and Betting Data](https://www.kaggle.com/datasets/tobycrabtree/nfl-scores-and-betting-data/data) (Kaggle, via Spreadspoke)
- Game-level data: scores, spreads, over/under lines, weather, stadium info, going back to the start of the Super Bowl era
- *Raw CSVs not included in this repo — see [Reproducing](#reproducing) below*

## Approach

1. **Data cleaning & merging** — combined game scores, team IDs, divisions, and stadium info into one dataset
2. **Feature engineering** (in R):
   - Elo ratings per team per game (using the `EloRating` package), including a home-field adjustment
   - Point spread and over/under outlier flags
   - Divisional matchup detection, week-of-season flags, weather-based features (cold, wind, rain, snow)
   - Rolling team offense/defense scoring averages
3. **Modeling** — the team built a logistic regression model (in Python) to predict game/season outcomes using the engineered features, evaluated coefficients and further diagnostics (see presentation, slides 17-20)
4. **Output** — weekly predicted winners, spread picks, and over/under picks exported for review

## Repo structure

```
├── scripts/
│   ├── spreadspoke.R    # Data cleaning, Elo ratings, and feature engineering
│   └── modeling.py      # Logistic regression / random forest modeling, transcribed from presentation
└── presentation/
    └── Predicting_Super_Bowl_Winners_Using_Python.pptx   # Full methodology, results, and conclusions
```

## Reproducing

This script uses R with packages: `xlsx`, `XML`, `RCurl`, `rvest`, `stringr`, `lubridate`, `EloRating`, `zoo`.

1. Download the Spreadspoke NFL dataset from Kaggle (scores, teams, stadiums CSVs)
2. Update the working directory path at the top of `spreadspoke.R`
3. Run the script to generate Elo ratings, spread/over-under features, and prediction outputs

## Notes

This was a group course project. The R feature-engineering pipeline and the Python modeling script are both included here to show my contribution to the data and modeling process — the original notebook file wasn't saved, so `modeling.py` was transcribed directly from the code shown in the team's presentation.
