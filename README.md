# MovieIQ — Predictive Analytics on Film Success

MovieIQ is an interactive Streamlit dashboard for exploring movie performance and estimating whether a film's
revenue will exceed its budget. It follows the supplied project brief and includes both `movies.csv` and the
provided `filtered_movies.csv` subset; choose either from the dashboard sidebar.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run MovieIQ.py
```

The app loads the CSV files beside `MovieIQ.py`; keep both data files in the project folder. Use the sidebar to filter
the overview and exploratory charts by primary genre and minimum average vote. Download filtered rows from the
overview, inspect statistical tests, and try the prediction form.

## Static chart snapshots

PNG snapshots of the main exploratory charts are saved in `assets/`. To regenerate them from `movies.csv`, run:

```powershell
python generate_assets.py
```

The script creates budget vs. revenue, genre distribution, genre success rate, outcome comparisons, and numeric
correlation charts.

## Outcome definition and preparation

The target is `success = 1` when `revenue > budget`, and `0` otherwise. The supplied `movies.csv` has 2,000
rows and seven columns. Rows with missing/non-numeric values in required numeric fields or a zero budget/revenue
are excluded for analysis and modeling. Genre strings are parsed into genre lists and a primary genre.

## Analysis and model

The app includes budget-versus-revenue exploration, genre counts and success rates, outcome comparisons for
popularity/runtime/vote average, a correlation heatmap, a Welch two-sample t-test, and a chi-square test.
The Random Forest uses budget, popularity, runtime, average vote, and one-hot encoded primary genre. It excludes
title (an identifier) and revenue (which defines the target). A stratified 80/20 split with a fixed random seed
is used; the dashboard reports accuracy, success precision/recall, a confusion matrix, and feature importance.

## Interpretation and limitations

Success here means gross revenue exceeds the reported budget; it does not mean profit after marketing,
distribution, or other costs. The dataset is small and may not represent future releases. Popularity and average
votes may be post-release signals, so the model is not a clean pre-release forecasting system. Its output is an
educational estimate, not investment advice or a guarantee. A stronger follow-up would use time-based validation,
inflation-adjusted outcomes, richer production and distribution data, and probability calibration.
