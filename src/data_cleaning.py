"""Reusable data cleaning and panel-building functions for the agribusiness pipeline."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew
from sklearn.preprocessing import MinMaxScaler, StandardScaler

logger = logging.getLogger(__name__)

ROOT_PATH: Path = Path(__file__).parent.parent
RAW_DATA_DIR: Path = ROOT_PATH / "data" / "raw"
PROCESSED_DATA_DIR: Path = ROOT_PATH / "data" / "processed"

AREA_MAPPING: dict[str, str] = {
    # World Bank (rainfall.csv) & Berkeley Earth (temp.csv) -> FAOSTAT canonical names
    "bolivia": "bolivia (plurinational state of)",
    "china": "china, mainland",
    "congo (democratic republic of the)": "democratic republic of the congo",
    "congo, dem. rep.": "democratic republic of the congo",
    "congo, rep.": "congo",
    "cote d'ivoire": "côte d'ivoire",
    "czech republic": "czechia",
    "guinea bissau": "guinea-bissau",
    "hong kong": "china, hong kong sar",
    "iran": "iran (islamic republic of)",
    "kyrgyz republic": "kyrgyzstan",
    "lao pdr": "lao people's democratic republic",
    "laos": "lao people's democratic republic",
    "macedonia": "the former yugoslav republic of macedonia",
    "micronesia": "micronesia (federated states of)",
    "moldova": "republic of moldova",
    "north korea": "democratic people's republic of korea",
    "russia": "russian federation",
    "slovak republic": "slovakia",
    "south korea": "republic of korea",
    "st. kitts and nevis": "saint kitts and nevis",
    "st. lucia": "saint lucia",
    "st. vincent and the grenadines": "saint vincent and the grenadines",
    "syria": "syrian arab republic",
    "taiwan": "china, taiwan province of",
    "tanzania": "united republic of tanzania",
    "united states": "united states of america",
    "venezuela": "venezuela (bolivarian republic of)",
    "venezuela, rb": "venezuela (bolivarian republic of)",
    "vietnam": "viet nam",
    "west bank and gaza": "occupied palestinian territory",
}

PESTICIDES_DROP_COLS: list[str] = ["domain", "element", "item", "unit"]
YIELD_DROP_COLS: list[str] = [
    "domain_code",
    "domain",
    "area_code",
    "element_code",
    "element",
    "item_code",
    "year_code",
    "unit",
]
POSITIVE_METRIC_COLS: list[str] = [
    "hg/ha_yield",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
]
DEFAULT_NUMERIC_FEATURES: tuple[str, ...] = (
    "hg/ha_yield",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
)


def _validate_non_empty(df: pd.DataFrame, table_name: str) -> None:
    """Ensure a DataFrame contains at least one row."""
    if df.empty:
        raise ValueError(f"{table_name} DataFrame must not be empty.")


def _validate_required_columns(
    df: pd.DataFrame, required_columns: Sequence[str], table_name: str
) -> None:
    """Ensure all required columns are present in a DataFrame."""
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise KeyError(
            f"{table_name} DataFrame is missing required columns: {missing}"
        )


def read_csv(file_name: str, file_path: Path = RAW_DATA_DIR) -> pd.DataFrame:
    """Read a CSV file into a non-empty DataFrame.

    Args:
        file_name: Name of the CSV file to load.
        file_path: Directory containing the CSV file. Defaults to RAW_DATA_DIR.

    Returns:
        Loaded pandas DataFrame.

    Raises:
        FileNotFoundError: If the target CSV file does not exist.
        ValueError: If the loaded CSV file contains zero rows.
    """
    target = file_path / file_name
    if not target.is_file():
        raise FileNotFoundError(f"CSV file not found: {target}")

    df: pd.DataFrame = pd.read_csv(target)
    _validate_non_empty(df, file_name)
    logger.info(
        "Loaded %d rows and %d columns from %s",
        len(df),
        len(df.columns),
        target,
    )
    return df


def standardize_data(df: pd.DataFrame, *, drop_na: bool = False) -> pd.DataFrame:
    """Standardize column names and string values in a DataFrame without mutation.

    Args:
        df: Input DataFrame to standardize.
        drop_na: Whether to drop rows containing any missing values.

    Returns:
        A new DataFrame with trimmed, lowercase snake_case column names and
        trimmed, lowercase string cell values.

    Raises:
        ValueError: If the input DataFrame is empty.
    """
    _validate_non_empty(df, "Input")
    cleaned = df.copy()

    cleaned.columns = (
        cleaned.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )

    for col in cleaned.columns:
        dtype = cleaned[col].dtype
        if dtype == np.dtype("O"):
            cleaned[col] = cleaned[col].map(
                lambda v: v.strip().lower() if isinstance(v, str) else v
            )
        elif pd.api.types.is_string_dtype(dtype):
            cleaned[col] = cleaned[col].str.strip().str.lower()

    if drop_na:
        cleaned = cleaned.dropna()

    return cleaned


def clean_pesticides(df: pd.DataFrame) -> pd.DataFrame:
    """Clean FAOSTAT pesticide consumption records to unique (area, year) grain.

    Args:
        df: Raw pesticides DataFrame.

    Returns:
        Cleaned DataFrame with columns ``['area', 'year', 'pesticides_tonnes']``.

    Raises:
        ValueError: If input is empty or no valid positive rows remain.
        KeyError: If required columns are missing.
    """
    cleaned = standardize_data(df)
    _validate_required_columns(cleaned, ("area", "year", "value"), "Pesticides")

    cleaned = cleaned.rename(columns={"value": "pesticides_tonnes"})
    cleaned["pesticides_tonnes"] = pd.to_numeric(
        cleaned["pesticides_tonnes"], errors="coerce"
    )
    cleaned["pesticides_tonnes"] = cleaned["pesticides_tonnes"].where(
        cleaned["pesticides_tonnes"] > 0, np.nan
    )
    cleaned = cleaned.dropna(subset=["area", "year", "pesticides_tonnes"])
    cleaned = cleaned.drop(columns=PESTICIDES_DROP_COLS, errors="ignore")
    cleaned = cleaned.reset_index(drop=True)
    _validate_non_empty(cleaned, "Cleaned pesticides")
    logger.info("Cleaned pesticides table: %d rows", len(cleaned))
    return cleaned


def clean_rainfall(df: pd.DataFrame) -> pd.DataFrame:
    """Clean World Bank annual rainfall records and harmonize country names.

    Args:
        df: Raw rainfall DataFrame.

    Returns:
        Cleaned DataFrame aggregated to unique ``(area, year)`` keys.

    Raises:
        ValueError: If input is empty or no valid positive rows remain.
        KeyError: If required columns are missing.
    """
    cleaned = standardize_data(df)
    _validate_required_columns(
        cleaned, ("area", "year", "average_rain_fall_mm_per_year"), "Rainfall"
    )

    cleaned["average_rain_fall_mm_per_year"] = pd.to_numeric(
        cleaned["average_rain_fall_mm_per_year"], errors="coerce"
    )
    cleaned["average_rain_fall_mm_per_year"] = cleaned[
        "average_rain_fall_mm_per_year"
    ].where(cleaned["average_rain_fall_mm_per_year"] > 0, np.nan)
    cleaned = cleaned.dropna(subset=["area", "year", "average_rain_fall_mm_per_year"])
    cleaned["area"] = cleaned["area"].replace(AREA_MAPPING)
    aggregated = cleaned.groupby(["area", "year"], as_index=False).agg(
        average_rain_fall_mm_per_year=("average_rain_fall_mm_per_year", "mean")
    )
    _validate_non_empty(aggregated, "Cleaned rainfall")
    logger.info("Cleaned rainfall table: %d rows", len(aggregated))
    return aggregated


def clean_temperature(
    df: pd.DataFrame, *, start_year: int = 1990
) -> pd.DataFrame:
    """Clean Berkeley Earth temperature records and harmonize country names.

    Args:
        df: Raw temperature DataFrame.
        start_year: Minimum year (inclusive) to retain. Defaults to 1990.

    Returns:
        Cleaned DataFrame aggregated to unique ``(area, year)`` keys.

    Raises:
        ValueError: If input is empty or no valid rows remain after filtering.
        KeyError: If required columns are missing.
    """
    cleaned = standardize_data(df).drop_duplicates()
    if "country" in cleaned.columns and "area" not in cleaned.columns:
        cleaned = cleaned.rename(columns={"country": "area"})
    _validate_required_columns(cleaned, ("area", "year", "avg_temp"), "Temperature")

    cleaned["avg_temp"] = pd.to_numeric(cleaned["avg_temp"], errors="coerce")
    cleaned = cleaned[cleaned["year"] >= start_year].copy()
    cleaned = cleaned.dropna(subset=["area", "year", "avg_temp"])
    cleaned["area"] = cleaned["area"].replace(AREA_MAPPING)
    aggregated = cleaned.groupby(["area", "year"], as_index=False).agg(
        avg_temp=("avg_temp", "mean")
    )
    _validate_non_empty(aggregated, "Cleaned temperature")
    logger.info("Cleaned temperature table: %d rows", len(aggregated))
    return aggregated


def clean_yield(
    df: pd.DataFrame, *, start_year: int = 1990, end_year: int = 2013
) -> pd.DataFrame:
    """Clean raw FAOSTAT crop yield records to unique (area, item, year) grain.

    Args:
        df: Raw crop yield DataFrame.
        start_year: Minimum year (inclusive) to retain. Defaults to 1990.
        end_year: Maximum year (inclusive) to retain. Defaults to 2013.

    Returns:
        Cleaned DataFrame with columns ``['area', 'item', 'year', 'hg/ha_yield']``.

    Raises:
        ValueError: If year bounds are invalid, input is empty, or no rows remain.
        KeyError: If required columns are missing.
    """
    if start_year > end_year:
        raise ValueError(
            f"start_year ({start_year}) must be <= end_year ({end_year})."
        )

    cleaned = standardize_data(df)
    _validate_required_columns(cleaned, ("area", "item", "year", "value"), "Yield")

    cleaned = cleaned[
        (cleaned["year"] >= start_year) & (cleaned["year"] <= end_year)
    ].copy()
    cleaned = cleaned.drop(columns=YIELD_DROP_COLS, errors="ignore")
    cleaned = cleaned.rename(columns={"value": "hg/ha_yield"})
    cleaned["hg/ha_yield"] = pd.to_numeric(cleaned["hg/ha_yield"], errors="coerce")
    cleaned["hg/ha_yield"] = cleaned["hg/ha_yield"].where(
        cleaned["hg/ha_yield"] > 0, np.nan
    )
    cleaned = cleaned.dropna(subset=["area", "item", "year", "hg/ha_yield"])
    cleaned = cleaned.reset_index(drop=True)
    _validate_non_empty(cleaned, "Cleaned yield")
    logger.info("Cleaned yield table: %d rows", len(cleaned))
    return cleaned


def build_master_panel(
    yield_df: pd.DataFrame,
    rainfall_df: pd.DataFrame,
    pesticides_df: pd.DataFrame,
    temp_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge all four cleaned tables into a validated country-crop-year panel.

    Args:
        yield_df: Cleaned yield DataFrame at ``(area, item, year)`` grain.
        rainfall_df: Cleaned rainfall DataFrame at ``(area, year)`` grain.
        pesticides_df: Cleaned pesticides DataFrame at ``(area, year)`` grain.
        temp_df: Cleaned temperature DataFrame at ``(area, year)`` grain.

    Returns:
        Merged, sorted, and validated master panel DataFrame.

    Raises:
        ValueError: If any input is empty, the merge produces zero rows,
            duplicate keys exist, nulls/non-finite values remain, or positive
            metric columns contain values <= 0.
        KeyError: If any input table is missing required merge or metric columns.
    """
    _validate_non_empty(yield_df, "Yield")
    _validate_non_empty(rainfall_df, "Rainfall")
    _validate_non_empty(pesticides_df, "Pesticides")
    _validate_non_empty(temp_df, "Temperature")

    _validate_required_columns(
        yield_df, ("area", "item", "year", "hg/ha_yield"), "Yield"
    )
    _validate_required_columns(
        rainfall_df, ("area", "year", "average_rain_fall_mm_per_year"), "Rainfall"
    )
    _validate_required_columns(
        pesticides_df, ("area", "year", "pesticides_tonnes"), "Pesticides"
    )
    _validate_required_columns(temp_df, ("area", "year", "avg_temp"), "Temperature")

    master = (
        yield_df.merge(
            rainfall_df, on=["area", "year"], how="inner", validate="many_to_one"
        )
        .merge(pesticides_df, on=["area", "year"], how="inner", validate="many_to_one")
        .merge(temp_df, on=["area", "year"], how="inner", validate="many_to_one")
        .sort_values(["area", "item", "year"])
        .reset_index(drop=True)
    )

    _validate_non_empty(master, "Merged master panel")
    if master.duplicated(subset=["area", "item", "year"]).any():
        raise ValueError(
            "Merged master panel contains duplicate (area, item, year) keys."
        )
    if master.isna().any().any():
        raise ValueError("Merged master panel contains unexpected missing values.")
    if not (master[POSITIVE_METRIC_COLS] > 0).all().all():
        raise ValueError(
            "Merged master panel has non-positive values in positive metrics."
        )

    logger.info(
        "Built master panel: %d rows, %d countries, %d crops (%d-%d)",
        len(master),
        master["area"].nunique(),
        master["item"].nunique(),
        int(master["year"].min()),
        int(master["year"].max()),
    )
    return master


def run_pipeline(output_filename: str = "cleaned_crop_yield.csv") -> pd.DataFrame:
    """Execute the full raw-to-processed data cleaning pipeline and save output.

    Args:
        output_filename: Filename written under PROCESSED_DATA_DIR. Defaults to
            ``'cleaned_crop_yield.csv'``.

    Returns:
        Final validated master panel DataFrame.

    Raises:
        FileNotFoundError: If any expected raw CSV file is missing.
        ValueError: If validation fails at any cleaning or merge stage.
        KeyError: If any raw CSV lacks required schema columns.
    """
    pesticides_clean = clean_pesticides(read_csv("pesticides.csv"))
    rainfall_clean = clean_rainfall(read_csv("rainfall.csv"))
    temp_clean = clean_temperature(read_csv("temp.csv"))
    yield_clean = clean_yield(read_csv("yield.csv"))

    master_df = build_master_panel(
        yield_df=yield_clean,
        rainfall_df=rainfall_clean,
        pesticides_df=pesticides_clean,
        temp_df=temp_clean,
    )

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    output_path = PROCESSED_DATA_DIR / output_filename
    master_df.to_csv(output_path, index=False)
    logger.info("Saved clean panel to %s (%s)", output_path, master_df.shape)
    return master_df


def summarize_per_crop_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize yield distribution and 1.5*IQR outlier counts per crop.

    Args:
        df: Cleaned panel DataFrame containing ``'item'`` and ``'hg/ha_yield'``.

    Returns:
        Summary DataFrame with per-crop bounds and IQR outlier counts.

    Raises:
        ValueError: If the input DataFrame is empty.
        KeyError: If required columns are missing.
    """
    _validate_non_empty(df, "Outlier summary input")
    _validate_required_columns(df, ("item", "hg/ha_yield"), "Outlier summary")

    rows: list[dict[str, object]] = []
    for item, group in df.groupby("item"):
        series = group["hg/ha_yield"]
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        lower_fence = max(0.0, q1 - 1.5 * iqr)
        upper_fence = q3 + 1.5 * iqr
        outliers = int(((series < lower_fence) | (series > upper_fence)).sum())
        rows.append(
            {
                "crop": str(item),
                "count": int(len(series)),
                "min": round(float(series.min()), 2),
                "median": round(float(series.median()), 2),
                "max": round(float(series.max()), 2),
                "upper_fence": round(upper_fence, 2),
                "iqr_outliers": outliers,
            }
        )

    return pd.DataFrame(rows).sort_values("median", ascending=False).reset_index(
        drop=True
    )


def summarize_numeric_features(
    df: pd.DataFrame, columns: Sequence[str] = DEFAULT_NUMERIC_FEATURES
) -> pd.DataFrame:
    """Compute descriptive statistics and global IQR outlier counts.

    Args:
        df: DataFrame to summarize.
        columns: Numeric columns to include in the summary.

    Returns:
        Summary DataFrame with count, mean, median, std, min, max, skewness,
        and IQR outlier counts.

    Raises:
        ValueError: If input is empty or ``columns`` is empty.
        KeyError: If any requested column is missing.
    """
    _validate_non_empty(df, "Feature summary input")
    if not columns:
        raise ValueError("columns must not be empty.")
    _validate_required_columns(df, columns, "Feature summary")

    rows: list[dict[str, object]] = []
    for col in columns:
        series = pd.to_numeric(df[col], errors="coerce").dropna()
        values = series.to_numpy(dtype=np.float64)
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))
        iqr = q3 - q1
        outliers = int(
            ((series < q1 - 1.5 * iqr) | (series > q3 + 1.5 * iqr)).sum()
        )
        rows.append(
            {
                "feature": col,
                "count": int(len(series)),
                "mean": round(float(series.mean()), 2),
                "median": round(float(series.median()), 2),
                "std": round(float(series.std()), 2),
                "min": round(float(series.min()), 2),
                "max": round(float(series.max()), 2),
                "skew": round(float(skew(values, bias=False)), 2),
                "iqr_outliers": outliers,
            }
        )

    return pd.DataFrame(rows)


def summarize_scaling_comparison(
    df: pd.DataFrame, columns: Sequence[str] = DEFAULT_NUMERIC_FEATURES
) -> pd.DataFrame:
    """Verify StandardScaler and MinMaxScaler readiness without altering saved data.

    Note: In Week 3 modeling, scalers must be fit inside a scikit-learn Pipeline
    after train_test_split to prevent data leakage.

    Args:
        df: Cleaned DataFrame to inspect scaling behavior on.
        columns: Numeric columns to scale.

    Returns:
        Summary DataFrame comparing raw vs. standardized and min-max ranges.

    Raises:
        ValueError: If input is empty or ``columns`` is empty.
        KeyError: If any requested column is missing.
    """
    _validate_non_empty(df, "Scaling summary input")
    if not columns:
        raise ValueError("columns must not be empty.")
    _validate_required_columns(df, columns, "Scaling summary")

    subset = df.loc[:, list(columns)].copy()
    z_values = StandardScaler().fit_transform(subset)
    mm_values = MinMaxScaler().fit_transform(subset)

    rows: list[dict[str, object]] = []
    for idx, col in enumerate(columns):
        rows.append(
            {
                "feature": col,
                "raw_mean": round(float(subset[col].mean()), 2),
                "raw_std": round(float(subset[col].std()), 2),
                "z_mean": round(float(z_values[:, idx].mean()), 4),
                "z_std": round(float(z_values[:, idx].std()), 4),
                "minmax_min": round(float(mm_values[:, idx].min()), 4),
                "minmax_max": round(float(mm_values[:, idx].max()), 4),
            }
        )

    return pd.DataFrame(rows)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    panel = run_pipeline()
    logger.info(
        "Pipeline complete: shape=%s, countries=%d",
        panel.shape,
        panel["area"].nunique(),
    )
