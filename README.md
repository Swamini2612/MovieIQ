# MovieIQ — Predictive Analytics on Film Success

MovieIQ is an interactive Streamlit dashboard for exploring movie performance and estimating whether a film's
revenue will exceed its budget.

## Live demo

**Open the deployed app:** [MovieIQ on Streamlit Community Cloud](https://movieiq-swamini26-predictive-analytics-on-film-success.streamlit.app/)

## Features

- Choose between the full movie dataset and the provided filtered subset.
- Filter the overview and exploratory charts by primary genre and minimum average vote.
- Explore budget versus revenue, genre counts and success rates, movie attributes by outcome, and numeric correlations.
- Review a Welch t-test and a chi-square test with explanations.
- Try a Random Forest success prediction and inspect held-out model metrics, a confusion matrix, and feature importance.
- Download the currently filtered movie table as a CSV.

## Run locally

Requirements: Python 3.11 or newer.

In PowerShell, open the project folder and run:

```powershell
cd "C:\Users\morya\OneDrive\Desktop\MovieIQ project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run MovieIQ.py
```

Streamlit opens the app in your browser, usually at `http://localhost:8501`. Keep the terminal running while you
use the app; press **Ctrl+C** in that terminal to stop it.

The CSV files must remain beside `MovieIQ.py`. If PowerShell blocks virtual-environment activation, run the
environment's Python directly instead:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run MovieIQ.py
```

## Deploy on Streamlit Community Cloud

This project is deployed at the live-demo link above. To deploy your own copy:

1. Push the project to a GitHub repository. Include `MovieIQ.py`, `requirements.txt`, and both CSV files.
2. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) with GitHub.
3. Select **Create app** and choose the repository and `main` branch.
4. Set the main file path to `MovieIQ.py`, then select **Deploy**.
5. Wait for the build to finish; Community Cloud installs the packages listed in `requirements.txt`.

The current GitHub repository is [Swamini2612/MovieIQ](https://github.com/Swamini2612/MovieIQ). Push later
changes to `main` to update the deployment. The repository and demo are public.

## Regenerate static chart images

PNG snapshots of the exploratory charts are in `assets/`. To recreate them from `movies.csv`, run:

```powershell
python generate_assets.py
```

This generates budget versus revenue, genre distribution, genre success rate, attributes by outcome, and numeric
correlation charts.

## Data and method

The target is `success = 1` when `revenue > budget`, and `0` otherwise. The full `movies.csv` contains 2,000 rows
and seven columns; `filtered_movies.csv` contains a pre-filtered subset. Rows with missing/non-numeric required
fields or a zero budget/revenue are excluded from analysis and modeling. Genre strings are parsed into genre
lists, with the first listed genre used as the primary genre.

The app compares popularity between success groups using Welch's two-sample t-test and tests the association
between primary genre and success with a chi-square test. It uses a significance threshold of α = 0.05.

The Random Forest uses budget, popularity, runtime, average vote, and one-hot encoded primary genre. It excludes
title (an identifier) and revenue (which defines the target). The model uses a stratified 80/20 train/test split
with a fixed random seed and reports accuracy, success precision and recall, a confusion matrix, and feature
importance.

## Limitations

Success here means reported revenue exceeds reported budget; it does not account for marketing, distribution, or
other costs. The data includes placeholder-style titles (for example, “Movie 1”), so verify its provenance and
describe it as demo data unless you have a confirmed source. The dataset is small and may not represent future
releases. Popularity and average votes may be post-release signals, so this is not a dependable pre-release
forecast. Treat model results as educational estimates, not guarantees or investment advice.
