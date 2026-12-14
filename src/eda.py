"""Reusable exploratory data analysis and plotting functions for Week 2."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import kurtosis, skew, spearmanr
import seaborn as sns

from src.data_cleaning import PROCESSED_DATA_DIR, ROOT_PATH

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

CLEANED_DATA_PATH: Path = PROCESSED_DATA_DIR / "cleaned_crop_yield.csv"
FIGURES_DIR: Path = ROOT_PATH / "reports" / "figures"

NUMERIC_FEATURES: tuple[str, ...] = (
    "hg/ha_yield",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
)
CORR_FEATURES: tuple[str, ...] = (
    "hg/ha_yield",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
    "year",
)
ROOT_CROPS: frozenset[str] = frozenset(
    {"potatoes", "cassava", "sweet potatoes", "yams", "plantains and others"}
)


@dataclass(frozen=True, slots=True)
class EDAResults:
    """Structured container holding Week 2 EDA tables and figure paths."""

    distributions: pd.DataFrame
    pearson_corr: pd.DataFrame
    spearman_corr: pd.DataFrame
    per_crop_corr: pd.DataFrame
    crop_growth: pd.DataFrame
    top_countries: pd.DataFrame
    bottom_countries: pd.DataFrame
    figure_paths: dict[str, Path]


def _validate_dataframe(df: pd.DataFrame, required: Sequence[str]) -> None:
    """Ensure DataFrame is non-empty and contains all required columns."""
    if df.empty:
        raise ValueError("Input DataFrame must not be empty.")
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")


def load_cleaned_data(path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned Week 1 dataset for exploratory analysis.

    Args:
        path: Path to ``cleaned_crop_yield.csv``.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the cleaned CSV file does not exist.
        ValueError: If the loaded DataFrame is empty.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {path}")
    df = pd.read_csv(path)
    _validate_dataframe(df, ("area", "item", "year", *NUMERIC_FEATURES))
    logger.info("Loaded cleaned dataset: %s", df.shape)
    return df


def compute_distribution_stats(
    df: pd.DataFrame, columns: Sequence[str] = NUMERIC_FEATURES
) -> pd.DataFrame:
    """Compute spread, skewness, and excess kurtosis for numeric features.

    Args:
        df: Cleaned panel DataFrame.
        columns: Numeric columns to analyze.

    Returns:
        Summary DataFrame with descriptive and shape statistics.
    """
    _validate_dataframe(df, columns)
    rows: list[dict[str, object]] = []
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        arr = series.to_numpy(dtype=np.float64)
        rows.append(
            {
                "feature": col,
                "count": int(len(series)),
                "mean": round(float(series.mean()), 2),
                "median": round(float(series.median()), 2),
                "std": round(float(series.std()), 2),
                "min": round(float(series.min()), 2),
                "max": round(float(series.max()), 2),
                "skewness": round(float(skew(arr, bias=False)), 2),
                "kurtosis": round(float(kurtosis(arr, bias=False)), 2),
            }
        )
    return pd.DataFrame(rows)


def compute_correlation_matrices(
    df: pd.DataFrame, columns: Sequence[str] = CORR_FEATURES
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute Pearson and Spearman correlation matrices.

    Args:
        df: Cleaned panel DataFrame.
        columns: Numeric columns included in correlation matrices.

    Returns:
        Tuple of ``(pearson_corr, spearman_corr)`` DataFrames.
    """
    _validate_dataframe(df, columns)
    subset = df.loc[:, list(columns)].copy()
    pearson_df = subset.corr(method="pearson", numeric_only=True).round(4)
    spearman_df = subset.corr(method="spearman", numeric_only=True).round(4)
    return pearson_df, spearman_df


def compute_per_crop_correlations(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Spearman correlations with yield within each crop type.

    Args:
        df: Cleaned panel DataFrame.

    Returns:
        DataFrame with per-crop Spearman correlations for pesticides,
        rainfall, and temperature against yield.
    """
    _validate_dataframe(
        df,
        (
            "item",
            "hg/ha_yield",
            "pesticides_tonnes",
            "average_rain_fall_mm_per_year",
            "avg_temp",
        ),
    )
    rows: list[dict[str, object]] = []
    for crop, group in df.groupby("item"):
        y = group["hg/ha_yield"].to_numpy(dtype=np.float64)
        r_pest = float(
            spearmanr(group["pesticides_tonnes"].to_numpy(dtype=np.float64), y)[0]
        )
        r_rain = float(
            spearmanr(
                group["average_rain_fall_mm_per_year"].to_numpy(dtype=np.float64),
                y,
            )[0]
        )
        r_temp = float(
            spearmanr(group["avg_temp"].to_numpy(dtype=np.float64), y)[0]
        )
        rows.append(
            {
                "crop": str(crop),
                "records": int(len(group)),
                "spearman_pesticides": round(r_pest, 3),
                "spearman_rainfall": round(r_rain, 3),
                "spearman_temp": round(r_temp, 3),
            }
        )
    return (
        pd.DataFrame(rows)
        .sort_values("spearman_pesticides", ascending=False)
        .reset_index(drop=True)
    )


def compute_crop_growth_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compare early (1990-1994) vs. late (2009-2013) mean yields per crop.

    Args:
        df: Cleaned panel DataFrame.

    Returns:
        DataFrame with early mean, late mean, and percentage growth per crop.
    """
    _validate_dataframe(df, ("item", "year", "hg/ha_yield"))
    early = df[df["year"] <= 1994].groupby("item")["hg/ha_yield"].mean()
    late = df[df["year"] >= 2009].groupby("item")["hg/ha_yield"].mean()
    summary = pd.DataFrame(
        {
            "crop": early.index.astype(str),
            "early_mean_1990_94": early.to_numpy(dtype=np.float64).round(1),
            "late_mean_2009_13": late.reindex(early.index)
            .to_numpy(dtype=np.float64)
            .round(1),
        }
    )
    summary["pct_growth"] = (
        (summary["late_mean_2009_13"] - summary["early_mean_1990_94"])
        / summary["early_mean_1990_94"]
        * 100.0
    ).round(1)
    return summary.sort_values("pct_growth", ascending=False).reset_index(
        drop=True
    )


def compute_country_rankings(
    df: pd.DataFrame, *, min_records: int = 20, top_n: int = 10
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identify top and bottom countries by mean crop yield.

    Args:
        df: Cleaned panel DataFrame.
        min_records: Minimum number of observations required per country.
        top_n: Number of top/bottom countries to return.

    Returns:
        Tuple of ``(top_countries, bottom_countries)`` DataFrames.
    """
    _validate_dataframe(df, ("area", "hg/ha_yield", "pesticides_tonnes"))
    grouped = (
        df.groupby("area")
        .agg(
            records=("hg/ha_yield", "count"),
            mean_yield=("hg/ha_yield", "mean"),
            median_yield=("hg/ha_yield", "median"),
            mean_pesticides=("pesticides_tonnes", "mean"),
        )
        .reset_index()
    )
    eligible = grouped[grouped["records"] >= min_records].copy()
    for col in ("mean_yield", "median_yield", "mean_pesticides"):
        eligible[col] = eligible[col].round(1)

    top_df = (
        eligible.sort_values("mean_yield", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )
    bottom_df = (
        eligible.sort_values("mean_yield", ascending=True)
        .head(min(top_n, 5))
        .reset_index(drop=True)
    )
    return top_df, bottom_df


def plot_feature_distributions(df: pd.DataFrame, output_path: Path) -> Path:
    """Save a 2x2 distribution figure for yield, rainfall, pesticides, and temp."""
    _validate_dataframe(df, NUMERIC_FEATURES)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    work["log10_pesticides"] = np.log10(work["pesticides_tonnes"])

    specs = [
        ("hg/ha_yield", "Crop Yield Distribution (hg/ha)", "#2D6A4F"),
        (
            "average_rain_fall_mm_per_year",
            "Annual Rainfall Distribution (mm/year)",
            "#40916C",
        ),
        (
            "log10_pesticides",
            "Pesticide Usage Distribution (log10 tonnes)",
            "#52B788",
        ),
        ("avg_temp", "Average Temperature Distribution (C)", "#1B4332"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(11.0, 7.5))
    try:
        for ax, (col, title, color) in zip(axes.ravel(), specs):
            sns.histplot(
                data=work,
                x=col,
                kde=True,
                bins=30,
                color=color,
                ax=ax,
            )
            ax.set_title(title, fontsize=11, fontweight="bold")
            ax.set_xlabel(col, fontsize=9.5)
            ax.set_ylabel("Count", fontsize=9.5)
            ax.grid(axis="y", linestyle="--", alpha=0.35)

        fig.suptitle(
            "Feature Distributions Across Global Agribusiness Panel (n = 15,794)",
            fontsize=13,
            fontweight="bold",
            y=1.02,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    logger.info("Saved distributions chart to %s", output_path)
    return output_path


def plot_yield_by_crop_boxplot(df: pd.DataFrame, output_path: Path) -> Path:
    """Save a horizontal boxplot of crop yield ordered by median yield."""
    _validate_dataframe(df, ("item", "hg/ha_yield"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    order = (
        df.groupby("item")["hg/ha_yield"]
        .median()
        .sort_values(ascending=False)
        .index.tolist()
    )

    fig, ax = plt.subplots(figsize=(10.0, 5.5))
    try:
        sns.boxplot(
            data=df,
            x="hg/ha_yield",
            y="item",
            order=order,
            color="#52B788",
            fliersize=2.2,
            ax=ax,
        )
        ax.set_title(
            "Crop Yield Spread and Outliers Across 10 Staple Crops",
            fontsize=12.5,
            fontweight="bold",
        )
        ax.set_xlabel("Yield (hg/ha)", fontsize=10)
        ax.set_ylabel("Crop Type (Item)", fontsize=10)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    logger.info("Saved crop boxplot to %s", output_path)
    return output_path


def plot_correlation_heatmaps(
    pearson_df: pd.DataFrame, spearman_df: pd.DataFrame, output_path: Path
) -> Path:
    """Save side-by-side Pearson and Spearman correlation heatmaps."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    short_labels = ["Yield", "Rainfall", "Pesticides", "Temp", "Year"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    try:
        for ax, corr_mat, title in (
            (axes[0], pearson_df, "Pearson Linear Correlation"),
            (axes[1], spearman_df, "Spearman Rank Correlation"),
        ):
            sns.heatmap(
                corr_mat,
                annot=True,
                fmt=".2f",
                cmap="coolwarm",
                vmin=-1.0,
                vmax=1.0,
                center=0.0,
                xticklabels=short_labels,
                yticklabels=short_labels,
                square=True,
                ax=ax,
            )
            ax.set_title(title, fontsize=11, fontweight="bold")

        fig.suptitle(
            "Correlation Structure & Multicollinearity Check",
            fontsize=13,
            fontweight="bold",
            y=1.03,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    logger.info("Saved correlation heatmaps to %s", output_path)
    return output_path


def plot_temporal_crop_trends(df: pd.DataFrame, output_path: Path) -> Path:
    """Save multi-line annual mean yield trends (1990-2013) for major crops."""
    _validate_dataframe(df, ("item", "year", "hg/ha_yield"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    focus_crops = [
        "potatoes",
        "cassava",
        "rice, paddy",
        "maize",
        "wheat",
        "soybeans",
    ]
    subset = df[df["item"].isin(focus_crops)].copy()
    trend = (
        subset.groupby(["year", "item"])["hg/ha_yield"]
        .mean()
        .reset_index()
    )

    fig, ax = plt.subplots(figsize=(10.5, 5.2))
    try:
        sns.lineplot(
            data=trend,
            x="year",
            y="hg/ha_yield",
            hue="item",
            marker="o",
            linewidth=2.0,
            ax=ax,
        )
        ax.set_title(
            "Temporal Yield Trends Across Key Staple Crops (1990-2013)",
            fontsize=12.5,
            fontweight="bold",
        )
        ax.set_xlabel("Year", fontsize=10)
        ax.set_ylabel("Mean Annual Yield (hg/ha)", fontsize=10)
        ax.legend(title="Crop Type", bbox_to_anchor=(1.02, 1), loc="upper left")
        ax.grid(True, linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    logger.info("Saved temporal trends chart to %s", output_path)
    return output_path


def plot_relationships_and_regions(
    df: pd.DataFrame, top_countries: pd.DataFrame, output_path: Path
) -> Path:
    """Save 2-panel chart: within-crop input relationship and top countries."""
    _validate_dataframe(df, ("item", "pesticides_tonnes", "hg/ha_yield"))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    work["log10_pesticides"] = np.log10(work["pesticides_tonnes"])
    work["crop_group"] = np.where(
        work["item"].isin(ROOT_CROPS),
        "Root / Tuber / Plantain",
        "Cereal / Legume",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    try:
        sns.scatterplot(
            data=work.sample(n=min(3500, len(work)), random_state=42),
            x="log10_pesticides",
            y="hg/ha_yield",
            hue="crop_group",
            alpha=0.45,
            s=22,
            ax=axes[0],
        )
        axes[0].set_title(
            "Pesticide Intensity vs. Yield by Crop Group",
            fontsize=11,
            fontweight="bold",
        )
        axes[0].set_xlabel("log10(Pesticides in Tonnes)", fontsize=9.5)
        axes[0].set_ylabel("Yield (hg/ha)", fontsize=9.5)
        axes[0].legend(title="Crop Group", fontsize=8.5)
        axes[0].grid(True, linestyle="--", alpha=0.35)

        ordered_top = top_countries.sort_values("mean_yield", ascending=True)
        axes[1].barh(
            ordered_top["area"],
            ordered_top["mean_yield"],
            color="#2D6A4F",
        )
        axes[1].set_title(
            "Top 10 Countries by Mean Yield (>=20 Records)",
            fontsize=11,
            fontweight="bold",
        )
        axes[1].set_xlabel("Mean Yield (hg/ha)", fontsize=9.5)
        axes[1].set_ylabel("Country / Area", fontsize=9.5)
        axes[1].grid(axis="x", linestyle="--", alpha=0.35)

        fig.suptitle(
            "Input-Yield Dynamics & Regional Productivity Leaders",
            fontsize=13,
            fontweight="bold",
            y=1.03,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    logger.info("Saved relationships and regions chart to %s", output_path)
    return output_path


def run_eda_pipeline(
    data_path: Path = CLEANED_DATA_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> EDAResults:
    """Execute the full Week 2 statistical EDA and chart generation pipeline.

    Args:
        data_path: Path to cleaned CSV dataset.
        figures_dir: Output directory for saved 300 DPI PNG figures.

    Returns:
        EDAResults dataclass containing all summary tables and chart paths.
    """
    df = load_cleaned_data(data_path)
    distributions = compute_distribution_stats(df)
    pearson_corr, spearman_corr = compute_correlation_matrices(df)
    per_crop_corr = compute_per_crop_correlations(df)
    crop_growth = compute_crop_growth_summary(df)
    top_countries, bottom_countries = compute_country_rankings(df)

    figure_paths = {
        "distributions": plot_feature_distributions(
            df, figures_dir / "week2_distributions.png"
        ),
        "crop_boxplot": plot_yield_by_crop_boxplot(
            df, figures_dir / "week2_yield_by_crop_boxplot.png"
        ),
        "correlation_heatmaps": plot_correlation_heatmaps(
            pearson_corr,
            spearman_corr,
            figures_dir / "week2_correlation_heatmaps.png",
        ),
        "temporal_trends": plot_temporal_crop_trends(
            df, figures_dir / "week2_temporal_trends.png"
        ),
        "relationships_regions": plot_relationships_and_regions(
            df, top_countries, figures_dir / "week2_relationships.png"
        ),
    }

    return EDAResults(
        distributions=distributions,
        pearson_corr=pearson_corr,
        spearman_corr=spearman_corr,
        per_crop_corr=per_crop_corr,
        crop_growth=crop_growth,
        top_countries=top_countries,
        bottom_countries=bottom_countries,
        figure_paths=figure_paths,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    results = run_eda_pipeline()
    logger.info("Week 2 EDA complete: %d figures saved", len(results.figure_paths))
