"""Unit tests for Week 2 EDA functions in src/eda.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.eda import (
    compute_correlation_matrices,
    compute_country_rankings,
    compute_crop_growth_summary,
    compute_distribution_stats,
    compute_per_crop_correlations,
    load_cleaned_data,
    run_eda_pipeline,
)


def _sample_panel() -> pd.DataFrame:
    """Create a small synthetic cleaned dataset for EDA unit tests."""
    return pd.DataFrame(
        {
            "area": ["india", "india", "india", "brazil", "brazil", "brazil"],
            "item": ["wheat", "wheat", "potatoes", "wheat", "wheat", "potatoes"],
            "year": [1990, 2000, 2012, 1991, 2001, 2013],
            "hg/ha_yield": [
                20000.0,
                26000.0,
                180000.0,
                18000.0,
                24000.0,
                210000.0,
            ],
            "average_rain_fall_mm_per_year": [
                1083.0,
                1083.0,
                1083.0,
                1761.0,
                1761.0,
                1761.0,
            ],
            "pesticides_tonnes": [
                40000.0,
                45000.0,
                55000.0,
                120000.0,
                160000.0,
                250000.0,
            ],
            "avg_temp": [24.0, 24.5, 25.0, 25.2, 25.6, 26.0],
        }
    )


def test_load_cleaned_data_reads_valid_csv(tmp_path: Path) -> None:
    """load_cleaned_data should load a valid CSV with required columns."""
    csv_path = tmp_path / "cleaned.csv"
    _sample_panel().to_csv(csv_path, index=False)

    df = load_cleaned_data(csv_path)

    assert df.shape == (6, 7)


def test_load_cleaned_data_raises_for_missing_file(tmp_path: Path) -> None:
    """load_cleaned_data should raise FileNotFoundError when missing."""
    with pytest.raises(FileNotFoundError):
        load_cleaned_data(tmp_path / "nonexistent.csv")


def test_compute_distribution_stats_returns_expected_rows() -> None:
    """compute_distribution_stats should compute skew and kurtosis per feature."""
    df = _sample_panel()

    stats = compute_distribution_stats(df)

    assert len(stats) == 4
    assert "skewness" in stats.columns
    assert "kurtosis" in stats.columns


def test_compute_correlation_matrices_returns_symmetric_frames() -> None:
    """compute_correlation_matrices should return Pearson and Spearman matrices."""
    df = _sample_panel()

    pearson, spearman = compute_correlation_matrices(df)

    assert pearson.shape == (5, 5)
    assert spearman.shape == (5, 5)
    assert pearson.loc["hg/ha_yield", "hg/ha_yield"] == 1.0


def test_compute_per_crop_correlations_groups_by_crop() -> None:
    """compute_per_crop_correlations should return one row per crop."""
    df = _sample_panel()

    result = compute_per_crop_correlations(df)

    assert set(result["crop"]) == {"wheat", "potatoes"}


def test_compute_crop_growth_summary_calculates_pct_growth() -> None:
    """compute_crop_growth_summary should compare 1990-94 vs 2009-13."""
    df = _sample_panel()

    growth = compute_crop_growth_summary(df)

    assert "pct_growth" in growth.columns
    assert len(growth) >= 1


def test_compute_country_rankings_filters_by_min_records() -> None:
    """compute_country_rankings should return top and bottom countries."""
    df = _sample_panel()

    top_df, bottom_df = compute_country_rankings(df, min_records=2, top_n=2)

    assert len(top_df) == 2
    assert len(bottom_df) == 2
    assert float(top_df["mean_yield"].iloc[0]) >= float(
        top_df["mean_yield"].iloc[1]
    )


def test_run_eda_pipeline_generates_all_five_charts(tmp_path: Path) -> None:
    """run_eda_pipeline should generate 5 PNG files in the target directory."""
    csv_path = tmp_path / "cleaned.csv"
    _sample_panel().to_csv(csv_path, index=False)
    fig_dir = tmp_path / "figures"

    results = run_eda_pipeline(data_path=csv_path, figures_dir=fig_dir)

    assert len(results.figure_paths) == 5
    for fig_path in results.figure_paths.values():
        assert fig_path.is_file()
        assert fig_path.stat().st_size > 0
