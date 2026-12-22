"""Generate static MovieIQ chart snapshots in the assets folder."""

import ast
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DATA_FILE = ROOT / "movies.csv"
PALETTE = {"Successful": "#9f3157", "Not successful": "#d9a441"}


def parse_genres(value: object) -> list[str]:
    if pd.isna(value):
        return []
    try:
        parsed = ast.literal_eval(str(value))
    except (ValueError, SyntaxError):
        return [part.strip() for part in str(value).split(",") if part.strip()]
    if not isinstance(parsed, list):
        return [str(parsed).strip()] if str(parsed).strip() else []
    return [
        str(item.get("name", "") if isinstance(item, dict) else item).strip()
        for item in parsed
        if str(item.get("name", "") if isinstance(item, dict) else item).strip()
    ]


def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_FILE)
    required = {
        "budget",
        "revenue",
        "popularity",
        "runtime",
        "vote_average",
        "title",
        "genres",
    }
    missing = required.difference(data.columns)
    if missing:
        raise ValueError(f"movies.csv is missing columns: {', '.join(sorted(missing))}")

    numeric = ["budget", "revenue", "popularity", "runtime", "vote_average"]
    for column in numeric:
        data[column] = pd.to_numeric(data[column], errors="coerce")
    data = data.dropna(subset=numeric).copy()
    data = data.loc[data["budget"].gt(0) & data["revenue"].gt(0)].copy()
    data["success"] = data["revenue"].gt(data["budget"])
    data["outcome"] = data["success"].map(
        {True: "Successful", False: "Not successful"}
    )
    data["main_genre"] = data["genres"].map(
        lambda value: (parse_genres(value) or ["Unknown"])[0]
    )
    return data


def save_budget_revenue(data: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(11, 7))
    sns.scatterplot(
        data=data,
        x="budget",
        y="revenue",
        hue="outcome",
        hue_order=["Successful", "Not successful"],
        palette=PALETTE,
        alpha=0.76,
        s=48,
        edgecolor="white",
        linewidth=0.25,
        ax=ax,
    )
    lower = min(data["budget"].min(), data["revenue"].min())
    upper = max(data["budget"].max(), data["revenue"].max())
    ax.plot([lower, upper], [lower, upper], "--", color="#59545e", linewidth=1.5, label="Revenue = budget")
    ax.set(xscale="log", yscale="log", xlabel="Budget (log scale)", ylabel="Revenue (log scale)")
    ax.set_title("Budget vs. Revenue", loc="left", fontweight="bold", pad=15)
    ax.legend(title="Outcome", frameon=True)
    fig.tight_layout()
    fig.savefig(ASSETS / "budget_vs_revenue.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_genre_distribution(data: pd.DataFrame) -> None:
    counts = data["main_genre"].value_counts().sort_values()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=counts.values, y=counts.index, color="#9f3157", ax=ax)
    ax.set(xlabel="Number of movies", ylabel="Primary genre")
    ax.set_title("Movie Count by Primary Genre", loc="left", fontweight="bold", pad=15)
    for index, count in enumerate(counts.values):
        ax.text(count + max(counts.values) * 0.012, index, f"{count:,}", va="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(ASSETS / "genre_distribution.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_genre_success(data: pd.DataFrame) -> None:
    summary = (
        data.groupby("main_genre", as_index=False)
        .agg(movie_count=("success", "size"), success_rate=("success", "mean"))
        .sort_values("success_rate")
    )
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = sns.barplot(
        data=summary,
        x="success_rate",
        y="main_genre",
        color="#9f3157",
        ax=ax,
    )
    ax.set(xlim=(0, 1), xlabel="Successful movies (revenue > budget)", ylabel="Primary genre")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{value:.0%}"))
    ax.set_title("Success Rate by Primary Genre", loc="left", fontweight="bold", pad=15)
    for bar, row in zip(bars.patches, summary.itertuples()):
        ax.text(
            min(row.success_rate + 0.015, 0.91),
            bar.get_y() + bar.get_height() / 2,
            f"{row.success_rate:.0%}  (n={row.movie_count})",
            va="center",
            fontsize=9,
        )
    fig.tight_layout()
    fig.savefig(ASSETS / "genre_success_rate.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_outcome_comparison(data: pd.DataFrame) -> None:
    features = [
        ("popularity", "Popularity"),
        ("runtime", "Runtime (minutes)"),
        ("vote_average", "Average vote"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, (feature, label) in zip(axes, features):
        sns.boxplot(
            data=data,
            x="outcome",
            y=feature,
            order=["Not successful", "Successful"],
            hue="outcome",
            hue_order=["Not successful", "Successful"],
            palette=PALETTE,
            legend=False,
            showfliers=False,
            ax=ax,
        )
        ax.set(xlabel="", ylabel=label)
        ax.tick_params(axis="x", rotation=16)
        ax.set_title(label, fontweight="bold")
    fig.suptitle("Movie Attributes by Outcome", x=0.04, ha="left", fontsize=17, fontweight="bold")
    fig.tight_layout()
    fig.savefig(ASSETS / "attributes_by_outcome.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def save_correlation_heatmap(data: pd.DataFrame) -> None:
    columns = ["budget", "revenue", "popularity", "runtime", "vote_average"]
    correlation = data[columns].corr()
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(
        correlation,
        annot=True,
        fmt=".2f",
        cmap=sns.diverging_palette(155, 345, as_cmap=True),
        vmin=-1,
        vmax=1,
        square=True,
        linewidths=0.8,
        cbar_kws={"label": "Pearson correlation"},
        ax=ax,
    )
    ax.set_title("Correlation Between Numeric Features", loc="left", fontweight="bold", pad=15)
    fig.tight_layout()
    fig.savefig(ASSETS / "correlation_heatmap.png", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Could not find dataset: {DATA_FILE}")
    ASSETS.mkdir(exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook", font_scale=0.95)
    data = load_data()
    if data.empty:
        raise ValueError("No usable movie rows found after cleaning the dataset.")

    save_budget_revenue(data)
    save_genre_distribution(data)
    save_genre_success(data)
    save_outcome_comparison(data)
    save_correlation_heatmap(data)

    print(f"Generated 5 chart snapshots from {len(data):,} usable movies:")
    for image_path in sorted(ASSETS.glob("*.png")):
        print(f"  {image_path.relative_to(ROOT)} ({image_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
