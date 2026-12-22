from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import chi2_contingency, ttest_ind
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_DIR = Path(__file__).resolve().parent
DATASETS = {
    "Full dataset · movies.csv": PROJECT_DIR / "movies.csv",
    "Provided subset · filtered_movies.csv": PROJECT_DIR / "filtered_movies.csv",
}
NUMERIC_FEATURES = ["budget", "popularity", "runtime", "vote_average"]
MODEL_FEATURES = NUMERIC_FEATURES + ["main_genre"]
SUCCESS_LABELS = {0: "Not successful", 1: "Successful"}
CHART_COLORS = ["#9f3157", "#d9a441", "#547a72", "#5a6386"]

st.set_page_config(
    page_title="MovieIQ | Film Success Analytics",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');
    :root { --ink: #191824; --wine: #8e294d; --gold: #d3a33c; --paper: #fbf8f2; }
    .stApp { background: var(--paper); color: var(--ink); }
    h1, h2, h3 { font-family: 'Playfair Display', Georgia, serif; }
    .hero { padding: 1.35rem 1.6rem; border-radius: 18px; color: white;
        background: linear-gradient(118deg, #211d2b 0%, #622842 66%, #973956 100%);
        margin-bottom: 1.2rem; }
    .hero h1 { color: white; font-size: clamp(2.1rem, 4vw, 3.2rem); margin: 0; }
    .hero p { color: #f2e8e4; margin: .35rem 0 0; font-size: 1rem; }
    .eyebrow { color: #e7bd60; text-transform: uppercase; letter-spacing: .16em;
        font: 700 .72rem 'DM Sans', sans-serif; }
    div[data-testid="stMetric"] { background: white; padding: 1rem 1.1rem;
        border: 1px solid #eee5db; border-radius: 13px; }
    .small-note { color: #625e68; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


def parse_genres(value: object) -> list[str]:
    """Turn TMDB-style genre strings into clean genre names."""
    if pd.isna(value):
        return []
    if isinstance(value, list):
        raw_genres = value
    else:
        try:
            raw_genres = ast.literal_eval(str(value))
        except (ValueError, SyntaxError):
            raw_genres = [part.strip() for part in str(value).split(",")]
    if not isinstance(raw_genres, list):
        return [str(raw_genres).strip()] if str(raw_genres).strip() else []
    names = []
    for genre in raw_genres:
        name = genre.get("name", "") if isinstance(genre, dict) else str(genre)
        if name and name.strip():
            names.append(name.strip())
    return names


@st.cache_data(show_spinner=False)
def load_movies(path: str, modified_time: float) -> pd.DataFrame:
    data = pd.read_csv(path)
    required = {
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average",
        "title",
        "genres",
    }
    missing_columns = required.difference(data.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing_columns))}")

    for column in NUMERIC_FEATURES + ["revenue"]:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data["genre_list"] = data["genres"].map(parse_genres)
    data["main_genre"] = data["genre_list"].map(lambda values: values[0] if values else "Unknown")
    data["success"] = (data["revenue"] > data["budget"]).astype("int8")

    valid = (
        data[NUMERIC_FEATURES + ["revenue"]].notna().all(axis=1)
        & data["budget"].gt(0)
        & data["revenue"].gt(0)
    )
    return data.loc[valid].reset_index(drop=True)


@st.cache_data(show_spinner=False)
def source_dimensions(path: str, modified_time: float) -> tuple[int, int]:
    data = pd.read_csv(path)
    return data.shape


@st.cache_resource(show_spinner="Training the Random Forest on the full dataset…")
def train_model(model_data: pd.DataFrame) -> tuple[Pipeline, pd.DataFrame, pd.Series]:
    features = model_data[MODEL_FEATURES]
    target = model_data["success"]
    preprocessor = ColumnTransformer(
        transformers=[
            ("genre", OneHotEncoder(handle_unknown="ignore"), ["main_genre"]),
        ],
        remainder="passthrough",
    )
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=350,
                    min_samples_leaf=2,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        stratify=target,
        random_state=42,
    )
    model.fit(x_train, y_train)
    return model, x_test, y_test


def money(value: float) -> str:
    if abs(value) >= 1_000_000_000:
        return f"${value / 1_000_000_000:,.2f}B"
    return f"${value / 1_000_000:,.1f}M"


def format_p_value(value: float) -> str:
    return "< 0.001" if value < 0.001 else f"{value:.4f}"


with st.sidebar:
    st.markdown("## 🎞️ MovieIQ")
    st.caption("Explore the data. Test the patterns. Imagine the next hit.")
    st.divider()
    available_sources = [label for label, path in DATASETS.items() if path.exists()]
    selected_source = st.selectbox("Dataset", available_sources)
    selected_path = DATASETS[selected_source]
    source_path = str(selected_path)
    source_modified = selected_path.stat().st_mtime
    movies = load_movies(source_path, source_modified)
    source_rows, source_columns = source_dimensions(source_path, source_modified)
    st.markdown("### Dashboard filters")
    genre_options = sorted(movies["main_genre"].unique().tolist())
    selected_genres = st.multiselect(
        "Genres",
        genre_options,
        default=genre_options,
        help="Choose one or more genres. These filters update the overview and EDA charts.",
    )
    vote_min, vote_max = float(movies["vote_average"].min()), float(movies["vote_average"].max())
    minimum_vote = st.slider(
        "Minimum average vote",
        min_value=vote_min,
        max_value=vote_max,
        value=vote_min,
        step=0.1,
    )
    st.divider()
    st.caption("Success = revenue greater than budget. Values are in the dataset's reported units.")

filtered = movies.loc[
    movies["main_genre"].isin(selected_genres)
    & movies["vote_average"].ge(minimum_vote)
].copy()
model, x_test, y_test = train_model(movies[MODEL_FEATURES + ["success"]])

st.markdown(
    """
    <div class="hero">
      <div class="eyebrow">Predictive analytics · Interactive film lab</div>
      <h1>MovieIQ</h1>
      <p>Discover what separates a box-office success from a miss — then explore a model's best estimate.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

overview_tab, explore_tab, stats_tab, model_tab, guide_tab = st.tabs(
    ["✨ Overview", "📊 Explore", "🧪 Statistical tests", "🤖 Prediction lab", "📚 Project guide"]
)

with overview_tab:
    st.subheader("The current cut")
    if filtered.empty:
        st.info("No movies match these filters. Add a genre or lower the minimum vote.")
    else:
        success_rate = filtered["success"].mean()
        kpi_cols = st.columns(4)
        kpi_cols[0].metric("Movies in view", f"{len(filtered):,}", f"of {len(movies):,} usable rows")
        kpi_cols[1].metric("Success rate", f"{success_rate:.1%}", "revenue > budget")
        kpi_cols[2].metric("Median budget", money(filtered["budget"].median()))
        kpi_cols[3].metric("Median revenue", money(filtered["revenue"].median()))

        left, right = st.columns([1.5, 1])
        with left:
            scatter = px.scatter(
                filtered,
                x="budget",
                y="revenue",
                color=filtered["success"].map(SUCCESS_LABELS),
                hover_name="title",
                hover_data={"main_genre": True, "popularity": ":.1f", "vote_average": ":.1f"},
                log_x=True,
                log_y=True,
                color_discrete_map={"Successful": "#9f3157", "Not successful": "#d9a441"},
                labels={"color": "Outcome", "budget": "Budget (log scale)", "revenue": "Revenue (log scale)"},
                title="Budget vs. revenue",
            )
            scatter.update_layout(legend_title_text="", height=420)
            st.plotly_chart(scatter, width="stretch")
        with right:
            genre_summary = (
                filtered.groupby("main_genre", as_index=False)
                .agg(movies=("success", "size"), success_rate=("success", "mean"))
                .sort_values("movies", ascending=True)
            )
            genre_chart = px.bar(
                genre_summary,
                x="success_rate",
                y="main_genre",
                orientation="h",
                color="success_rate",
                color_continuous_scale=["#edcf83", "#9f3157"],
                hover_data={"movies": True, "success_rate": ":.1%"},
                labels={"success_rate": "Success rate", "main_genre": "Genre"},
                title="Success rate by genre",
            )
            genre_chart.update_layout(coloraxis_showscale=False, height=420, xaxis_tickformat=".0%")
            st.plotly_chart(genre_chart, width="stretch")

        st.markdown("#### Browse the filtered titles")
        display = filtered[["title", "main_genre", "budget", "revenue", "popularity", "runtime", "vote_average", "success"]]
        display = display.rename(columns={"main_genre": "genre", "success": "success"})
        st.dataframe(
            display.sort_values("revenue", ascending=False),
            width="stretch",
            hide_index=True,
            column_config={
                "budget": st.column_config.NumberColumn(format="$%d"),
                "revenue": st.column_config.NumberColumn(format="$%d"),
                "popularity": st.column_config.NumberColumn(format="%.1f"),
                "vote_average": st.column_config.NumberColumn(format="%.2f"),
                "success": st.column_config.NumberColumn("Success (1/0)", format="%d"),
            },
        )
        st.download_button(
            "⬇️ Download filtered movies (CSV)",
            data=display.to_csv(index=False).encode("utf-8"),
            file_name="movieiq_filtered_movies.csv",
            mime="text/csv",
        )

with explore_tab:
    st.subheader("Explore the signals")
    st.caption("Charts respond to the genre and vote filters in the sidebar.")
    if filtered.empty:
        st.info("Adjust the sidebar filters to see the exploratory charts.")
    else:
        first, second = st.columns(2)
        with first:
            genre_counts = (
                filtered["main_genre"].value_counts().rename_axis("genre").reset_index(name="movies")
            )
            count_chart = px.bar(
                genre_counts.sort_values("movies"),
                x="movies",
                y="genre",
                orientation="h",
                color_discrete_sequence=["#9f3157"],
                title="Most common genres",
                labels={"movies": "Movie count", "genre": "Genre"},
            )
            st.plotly_chart(count_chart, width="stretch")
        with second:
            genre_rates = (
                filtered.groupby("main_genre", as_index=False)
                .agg(movies=("success", "size"), success_rate=("success", "mean"))
                .query("movies >= 5")
                .sort_values("success_rate", ascending=False)
            )
            rate_chart = px.bar(
                genre_rates,
                x="main_genre",
                y="success_rate",
                color="success_rate",
                color_continuous_scale=["#edcf83", "#9f3157"],
                hover_data={"movies": True, "success_rate": ":.1%"},
                title="Genre success rate (at least 5 movies)",
                labels={"main_genre": "Genre", "success_rate": "Success rate"},
            )
            rate_chart.update_layout(coloraxis_showscale=False, yaxis_tickformat=".0%")
            st.plotly_chart(rate_chart, width="stretch")

        st.markdown("#### How do movie attributes differ by outcome?")
        metric_cols = st.columns(3)
        for col, feature, label in zip(
            metric_cols,
            ["popularity", "runtime", "vote_average"],
            ["Popularity", "Runtime (minutes)", "Average vote"],
        ):
            with col:
                box = px.box(
                    filtered,
                    x=filtered["success"].map(SUCCESS_LABELS),
                    y=feature,
                    color=filtered["success"].map(SUCCESS_LABELS),
                    color_discrete_map={"Successful": "#9f3157", "Not successful": "#d9a441"},
                    points="outliers",
                    labels={"x": "Outcome", feature: label, "color": "Outcome"},
                    title=label,
                )
                box.update_layout(showlegend=False)
                st.plotly_chart(box, width="stretch")

        st.markdown("#### Numeric-feature correlation")
        correlation = filtered[NUMERIC_FEATURES + ["revenue"]].corr(numeric_only=True)
        heatmap = go.Figure(
            data=go.Heatmap(
                z=correlation.values,
                x=correlation.columns,
                y=correlation.index,
                zmin=-1,
                zmax=1,
                colorscale=[[0, "#547a72"], [0.5, "#fbf8f2"], [1, "#9f3157"]],
                text=np.round(correlation.values, 2),
                texttemplate="%{text}",
                hovertemplate="%{y} × %{x}: %{z:.2f}<extra></extra>",
            )
        )
        heatmap.update_layout(title="Pearson correlation matrix", height=470)
        st.plotly_chart(heatmap, width="stretch")
        st.info(
            "Correlation measures linear association, not causation. Revenue is used in this EDA view "
            "to describe the data, but it is deliberately excluded from model inputs."
        )

with stats_tab:
    st.subheader("Do the patterns look statistically meaningful?")
    successful = movies.loc[movies["success"].eq(1)]
    unsuccessful = movies.loc[movies["success"].eq(0)]
    t_stat, t_p = ttest_ind(
        successful["popularity"],
        unsuccessful["popularity"],
        equal_var=False,
        nan_policy="omit",
    )
    genre_table = pd.crosstab(movies["main_genre"], movies["success"])
    chi2, chi_p, degrees, _ = chi2_contingency(genre_table)
    sig_level = 0.05

    test_a, test_b = st.columns(2)
    with test_a:
        st.markdown("### Welch's t-test · Popularity")
        st.write("**H₀:** Average popularity is the same for successful and unsuccessful movies.")
        st.write("**H₁:** The average popularity differs between the two outcome groups.")
        st.metric("p-value", format_p_value(float(t_p)))
        st.write(
            f"Mean popularity: **{successful['popularity'].mean():.2f}** for successful movies "
            f"vs **{unsuccessful['popularity'].mean():.2f}** for unsuccessful movies."
        )
        st.success(
            "Reject H₀ at α = 0.05: the observed difference is statistically significant."
            if t_p < sig_level
            else "Do not reject H₀ at α = 0.05: this test did not find a statistically significant difference."
        )
    with test_b:
        st.markdown("### Chi-square test · Genre")
        st.write("**H₀:** Genre and success are independent.")
        st.write("**H₁:** Genre and success are associated.")
        st.metric("p-value", format_p_value(float(chi_p)))
        st.write(f"χ² = **{chi2:.2f}**, degrees of freedom = **{degrees}**.")
        st.success(
            "Reject H₀ at α = 0.05: genre and success are associated in this dataset."
            if chi_p < sig_level
            else "Do not reject H₀ at α = 0.05: this test did not find an association."
        )
    st.caption(
        "A p-value is the probability, assuming the null hypothesis is true, of seeing a result at least "
        "as extreme as this one. It is not the probability that the null hypothesis is true. We use α = 0.05 "
        "as a conventional threshold; statistical significance does not establish practical importance or causation."
    )
    with st.expander("Test assumptions and counts"):
        st.write(
            f"Welch's t-test uses unequal-variance groups (n = {len(successful):,} successful, "
            f"n = {len(unsuccessful):,} unsuccessful). The chi-square test uses the full genre-by-outcome "
            "contingency table. These tests describe association in this dataset, not a causal effect."
        )
        st.dataframe(genre_table, width="stretch")

with model_tab:
    st.subheader("Prediction lab")
    st.markdown(
        "Set the information available about a hypothetical film. The model estimates whether revenue "
        "will exceed budget; it does **not** see the film's actual revenue."
    )
    left, right = st.columns([1, 1.2])
    with left:
        with st.form("movie_prediction"):
            chosen_genre = st.selectbox("Primary genre", genre_options)
            budget = st.number_input("Production budget", min_value=1_000_000, value=50_000_000, step=5_000_000)
            popularity = st.number_input("Expected popularity", min_value=0.0, value=35.0, step=1.0)
            runtime = st.number_input("Runtime (minutes)", min_value=1, max_value=400, value=110)
            vote_average = st.number_input("Expected average vote (0–10)", min_value=0.0, max_value=10.0, value=6.5, step=0.1)
            submitted = st.form_submit_button("Estimate success", type="primary", width="stretch")
    with right:
        if submitted:
            sample = pd.DataFrame(
                [
                    {
                        "budget": budget,
                        "popularity": popularity,
                        "runtime": runtime,
                        "vote_average": vote_average,
                        "main_genre": chosen_genre,
                    }
                ]
            )
            probability = float(model.predict_proba(sample)[0, 1])
            predicted_class = int(model.predict(sample)[0])
            if predicted_class:
                st.success(f"Model estimate: **{probability:.1%} chance of success**")
            else:
                st.warning(f"Model estimate: **{probability:.1%} chance of success**")
            st.progress(probability)
            st.caption(
                f"Predicted class: **{SUCCESS_LABELS[predicted_class]}**. This probability is a model score, "
                "not a guarantee or a calibrated real-world forecast."
            )
        else:
            st.info("Enter the movie details and select **Estimate success** to see a prediction.")
        st.warning(
            "Planning caveat: popularity and average votes may be measured after release, and budgets/revenues "
            "can be uncertain. This dataset is small and may not represent future films. Treat this as an "
            "educational decision-support demo, not investment advice."
        )

    st.divider()
    st.markdown("### Held-out model evaluation")
    predictions = model.predict(x_test)
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    metric_cols = st.columns(3)
    metric_cols[0].metric("Accuracy", f"{accuracy:.1%}")
    metric_cols[1].metric("Precision · success", f"{precision:.1%}")
    metric_cols[2].metric("Recall · success", f"{recall:.1%}")
    st.caption(
        "The model uses a stratified 80/20 train/test split (random state 42). Accuracy is the share of "
        "correct predictions; precision measures how often predicted successes are successful; recall measures "
        "how many actual successes are found."
    )
    matrix, importance_col = st.columns(2)
    with matrix:
        matrix_values = confusion_matrix(y_test, predictions, labels=[0, 1])
        matrix_chart = px.imshow(
            matrix_values,
            text_auto=True,
            x=["Predicted not successful", "Predicted successful"],
            y=["Actual not successful", "Actual successful"],
            color_continuous_scale=["#fbf8f2", "#9f3157"],
            aspect="auto",
            title="Confusion matrix",
        )
        matrix_chart.update_layout(coloraxis_showscale=False)
        st.plotly_chart(matrix_chart, width="stretch")
    with importance_col:
        transformer = model.named_steps["preprocessor"]
        feature_names = transformer.get_feature_names_out()
        importances = model.named_steps["classifier"].feature_importances_
        importance_data = (
            pd.DataFrame({"feature": feature_names, "importance": importances})
            .sort_values("importance", ascending=False)
            .head(10)
            .sort_values("importance")
        )
        importance_data["feature"] = importance_data["feature"].str.replace(
            "genre__main_genre_", "", regex=False
        ).str.replace("remainder__", "", regex=False)
        importance_chart = px.bar(
            importance_data,
            x="importance",
            y="feature",
            orientation="h",
            color_discrete_sequence=["#9f3157"],
            title="Most important model features",
            labels={"importance": "Relative importance", "feature": ""},
        )
        st.plotly_chart(importance_chart, width="stretch")
    st.caption(
        "Feature importance is a model diagnostic, not proof of causation. Revenue is excluded because it "
        "defines the outcome; title is excluded because it is an identifier. Budget remains an input, so "
        "the model learns historical associations rather than predicting from pre-release certainty."
    )

with guide_tab:
    st.subheader("Project brief · answers and methods")
    st.markdown("#### Stage 0 — Problem statement")
    st.markdown(
        "- **Success rule:** `success = 1` when `revenue > budget`; otherwise `success = 0`.\n"
        "- Studios can compare project assumptions and investors can understand risk before committing resources. "
        "The model is educational and should not be used as a guarantee.\n"
        "- **Objective:** examine the supplied films, test patterns, train/evaluate a classifier, and expose its "
        "limitations in an interactive dashboard.\n"
        "- Classification assigns each movie to one of two target classes: successful (1) or not successful (0)."
    )
    st.markdown("#### Stage 1 — Data preparation")
    st.write(
        f"The selected source contains **{source_rows:,} rows and {source_columns} columns**. "
        f"After excluding rows with missing/non-numeric "
        f"model values or zero budget/revenue, **{len(movies):,} rows** remain. The usable dataset has "
        f"**{movies.isna().sum().sum():,} missing values** across the model fields and **"
        f"{int((movies['budget'].eq(0) | movies['revenue'].eq(0)).sum())} zero-budget/revenue rows**."
    )
    st.write(
        f"**{movies['success'].mean():.1%}** of usable movies are successful. The target is imbalanced, "
        "so the model uses class weighting and reports precision, recall, and a confusion matrix alongside accuracy."
    )
    st.write(
        "Genre values are parsed into a list and a primary genre. The primary genre supports filters and the "
        "multi-category analysis; it is one-hot encoded for the Random Forest."
    )
    st.markdown("#### Stage 2 — Exploratory analysis")
    st.write(
        "The interactive charts compare budget and revenue, rank genres by count and success rate, compare "
        "popularity/runtime/vote averages across outcomes, and show correlations. Use the sidebar filters to "
        "focus the overview and EDA. Correlation and visual differences are descriptive, not causal."
    )
    st.markdown("#### Stage 3 — Statistical testing")
    st.write(
        f"Welch's two-sample t-test compares popularity between outcome groups (p = **{format_p_value(float(t_p))}**). "
        f"The chi-square test checks association between primary genre and success (p = **{format_p_value(float(chi_p))}**). "
        "Both use α = 0.05. A p-value quantifies how surprising the data are under the null hypothesis; it does not "
        "measure effect size or the probability that the null is true."
    )
    st.markdown("#### Stage 4 — Predictive model")
    st.write(
        "The model uses budget, popularity, runtime, average vote, and one-hot encoded primary genre. Title is an "
        "identifier and revenue would leak the target definition, so both are excluded. Data is split 80/20 with "
        "stratification; the held-out portion estimates performance on unseen rows. A Random Forest combines many "
        "decision trees trained on varied samples/features and aggregates their class predictions."
    )
    st.write(
        f"On the held-out test set: accuracy **{accuracy:.1%}**, success precision **{precision:.1%}**, "
        f"and success recall **{recall:.1%}**. The confusion matrix and feature importances are shown in the "
        "Prediction lab. Feature importance does not mean a feature causes success."
    )
    st.markdown("#### Stage 5 — Dashboard and limitations")
    st.write(
        "This app provides genre/vote filters, interactive EDA, statistical tests, a model evaluation, and an "
        "editable prediction form. To run locally: `pip install -r requirements.txt` then "
        "`streamlit run MovieIQ.py`."
    )
    st.info(
        "**Reflection:** confidence should be limited. The dataset has only 2,000 records, uses revenue greater "
        "than budget as a simplified success definition, and may not reflect marketing, distribution, inflation, "
        "or audience changes. Popularity and votes may be post-release information. With more time, validate on "
        "time-separated real-world films, add inflation-adjusted revenue and marketing/distribution variables, "
        "and calibrate probabilities."
    )
