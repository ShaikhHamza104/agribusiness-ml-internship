"""Unit tests for data cleaning functions in src/data_cleaning.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.data_cleaning import (
    build_master_panel,
    clean_pesticides,
    clean_rainfall,
    clean_temperature,
    clean_yield,
    read_csv,
    standardize_data,
    summarize_numeric_features,
    summarize_per_crop_outliers,
    summarize_scaling_comparison,
)


def test_read_csv_loads_valid_file(tmp_path: Path) -> None:
    """read_csv should load a non-empty CSV file into a DataFrame."""
    csv_file = tmp_path / "sample.csv"
    csv_file.write_text("Area,Year\nIndia,2000\n", encoding="utf-8")

    result = read_csv("sample.csv", file_path=tmp_path)

    assert result.shape == (1, 2)
    assert list(result.columns) == ["Area", "Year"]


def test_read_csv_raises_for_missing_file(tmp_path: Path) -> None:
    """read_csv should raise FileNotFoundError if the file does not exist."""
    with pytest.raises(FileNotFoundError):
        read_csv("missing.csv", file_path=tmp_path)


def test_read_csv_raises_for_empty_csv(tmp_path: Path) -> None:
    """read_csv should raise ValueError when a CSV has zero data rows."""
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("Area,Year\n", encoding="utf-8")

    with pytest.raises(ValueError):
        read_csv("empty.csv", file_path=tmp_path)


def test_standardize_data_cleans_text_without_mutating_input() -> None:
    """standardize_data should normalize columns/strings and copy input."""
    raw = pd.DataFrame(
        {
            " Area ": [" India ", " Brazil "],
            "Crop Name": [" Maize ", None],
        }
    )

    result = standardize_data(raw)

    assert list(result.columns) == ["area", "crop_name"]
    assert result.loc[0, "area"] == "india"
    assert result.loc[0, "crop_name"] == "maize"
    assert pd.isna(result.loc[1, "crop_name"])
    assert list(raw.columns) == [" Area ", "Crop Name"]


def test_standardize_data_drop_na_option() -> None:
    """standardize_data(drop_na=True) should remove rows containing nulls."""
    raw = pd.DataFrame({"Area": ["India", "Brazil"], "Value": [10.0, None]})

    result = standardize_data(raw, drop_na=True)

    assert len(result) == 1
    assert result.iloc[0]["area"] == "india"


def test_standardize_data_raises_on_empty_dataframe() -> None:
    """standardize_data should reject empty DataFrames."""
    empty = pd.DataFrame({"Area": pd.Series(dtype="str")})

    with pytest.raises(ValueError):
        standardize_data(empty)


def test_clean_pesticides_drops_zero_values_and_metadata() -> None:
    """clean_pesticides should drop metadata cols and zero/negative entries."""
    raw = pd.DataFrame(
        {
            "Domain": ["Pesticides Use", "Pesticides Use"],
            "Area": ["Albania", "Jordan"],
            "Element": ["Use", "Use"],
            "Item": ["Pesticides (total)", "Pesticides (total)"],
            "Year": [1994, 1994],
            "Unit": ["tonnes", "tonnes"],
            "Value": [201.0, 0.0],
        }
    )

    result = clean_pesticides(raw)

    assert list(result.columns) == ["area", "year", "pesticides_tonnes"]
    assert len(result) == 1
    assert result.loc[0, "area"] == "albania"
    assert result.loc[0, "pesticides_tonnes"] == 201.0


def test_clean_pesticides_raises_on_missing_column() -> None:
    """clean_pesticides should raise KeyError if required columns are absent."""
    bad = pd.DataFrame({"Area": ["Albania"], "Year": [1994]})

    with pytest.raises(KeyError):
        clean_pesticides(bad)


def test_clean_rainfall_handles_placeholders_and_maps_countries() -> None:
    """clean_rainfall should drop '..' placeholders and map country names."""
    raw = pd.DataFrame(
        {
            " Area": ["United States", "Bahamas", "Monaco"],
            "Year": [2000, 1990, 1990],
            "average_rain_fall_mm_per_year": ["715", "..", None],
        }
    )

    result = clean_rainfall(raw)

    assert len(result) == 1
    assert result.loc[0, "area"] == "united states of america"
    assert result.loc[0, "average_rain_fall_mm_per_year"] == 715.0


def test_clean_temperature_filters_years_drops_nulls_and_averages() -> None:
    """clean_temperature should keep 1990+, drop nulls, and average stations."""
    raw = pd.DataFrame(
        {
            "year": [1985, 1990, 1990, 1990, 1991],
            "country": ["Argentina", "Argentina", "Argentina", "Argentina", "Russia"],
            "avg_temp": [15.0, 17.0, 17.0, 18.0, None],
        }
    )

    result = clean_temperature(raw)

    assert len(result) == 1
    assert result.loc[0, "area"] == "argentina"
    assert result.loc[0, "year"] == 1990
    assert result.loc[0, "avg_temp"] == pytest.approx(17.5)


def test_clean_yield_filters_year_window_and_non_positive_values() -> None:
    """clean_yield should filter years, drop extra cols, and drop <= 0 yields."""
    raw = pd.DataFrame(
        {
            "Domain Code": ["QC", "QC", "QC"],
            "Area": ["India", "India", "India"],
            "Item": ["Wheat", "Wheat", "Wheat"],
            "Year": [1989, 2000, 2001],
            "Unit": ["hg/ha", "hg/ha", "hg/ha"],
            "Value": [20000, 25000, 0],
        }
    )

    result = clean_yield(raw)

    assert list(result.columns) == ["area", "item", "year", "hg/ha_yield"]
    assert len(result) == 1
    assert result.loc[0, "year"] == 2000
    assert result.loc[0, "hg/ha_yield"] == 25000


def test_clean_yield_raises_for_invalid_year_bounds() -> None:
    """clean_yield should reject start_year > end_year."""
    raw = pd.DataFrame(
        {"Area": ["India"], "Item": ["Wheat"], "Year": [2000], "Value": [25000]}
    )

    with pytest.raises(ValueError):
        clean_yield(raw, start_year=2015, end_year=2000)


def test_build_master_panel_merges_valid_tables() -> None:
    """build_master_panel should merge all 4 cleaned tables on (area, year)."""
    yield_df = pd.DataFrame(
        {"area": ["india"], "item": ["wheat"], "year": [2000], "hg/ha_yield": [27000.0]}
    )
    rainfall_df = pd.DataFrame(
        {"area": ["india"], "year": [2000], "average_rain_fall_mm_per_year": [1083.0]}
    )
    pesticides_df = pd.DataFrame(
        {"area": ["india"], "year": [2000], "pesticides_tonnes": [44957.0]}
    )
    temp_df = pd.DataFrame({"area": ["india"], "year": [2000], "avg_temp": [25.1]})

    result = build_master_panel(yield_df, rainfall_df, pesticides_df, temp_df)

    assert result.shape == (1, 7)
    assert list(result.columns) == [
        "area",
        "item",
        "year",
        "hg/ha_yield",
        "average_rain_fall_mm_per_year",
        "pesticides_tonnes",
        "avg_temp",
    ]


def test_build_master_panel_raises_when_merge_is_empty() -> None:
    """build_master_panel should raise ValueError if no keys overlap."""
    yield_df = pd.DataFrame(
        {"area": ["india"], "item": ["wheat"], "year": [2000], "hg/ha_yield": [27000.0]}
    )
    rainfall_df = pd.DataFrame(
        {"area": ["brazil"], "year": [2000], "average_rain_fall_mm_per_year": [1761.0]}
    )
    pesticides_df = pd.DataFrame(
        {"area": ["india"], "year": [2000], "pesticides_tonnes": [44957.0]}
    )
    temp_df = pd.DataFrame({"area": ["india"], "year": [2000], "avg_temp": [25.1]})

    with pytest.raises(ValueError):
        build_master_panel(yield_df, rainfall_df, pesticides_df, temp_df)


def test_summarize_per_crop_outliers_counts_iqr_extremes() -> None:
    """summarize_per_crop_outliers should flag extreme yield values per crop."""
    df = pd.DataFrame(
        {
            "item": ["wheat", "wheat", "wheat", "wheat", "wheat", "potatoes"],
            "hg/ha_yield": [20000.0, 21000.0, 22000.0, 23000.0, 95000.0, 160000.0],
        }
    )

    result = summarize_per_crop_outliers(df)

    wheat_row = result[result["crop"] == "wheat"].iloc[0]
    assert wheat_row["iqr_outliers"] == 1
    assert len(result) == 2


def test_summarize_numeric_features_returns_expected_columns() -> None:
    """summarize_numeric_features should compute summary stats per column."""
    df = pd.DataFrame(
        {
            "hg/ha_yield": [100.0, 200.0, 300.0],
            "average_rain_fall_mm_per_year": [500.0, 600.0, 700.0],
            "pesticides_tonnes": [10.0, 20.0, 30.0],
            "avg_temp": [20.0, 21.0, 22.0],
        }
    )

    result = summarize_numeric_features(df)

    assert len(result) == 4
    assert list(result["feature"]) == [
        "hg/ha_yield",
        "average_rain_fall_mm_per_year",
        "pesticides_tonnes",
        "avg_temp",
    ]


def test_summarize_scaling_comparison_checks_zscore_and_minmax() -> None:
    """summarize_scaling_comparison should verify z-score and min-max bounds."""
    df = pd.DataFrame(
        {
            "hg/ha_yield": [100.0, 200.0, 300.0],
            "average_rain_fall_mm_per_year": [500.0, 600.0, 700.0],
            "pesticides_tonnes": [10.0, 20.0, 30.0],
            "avg_temp": [20.0, 21.0, 22.0],
        }
    )

    result = summarize_scaling_comparison(df)

    assert (result["z_mean"] == 0.0).all()
    assert (result["z_std"] == 1.0).all()
    assert (result["minmax_min"] == 0.0).all()
    assert (result["minmax_max"] == 1.0).all()
