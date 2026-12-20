"""Unit tests for Week 3 modeling functions in src/model.py."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from src.model import (
    extract_feature_importances,
    load_modeling_data,
    run_modeling_pipeline,
    split_features_target,
    train_and_evaluate_model,
)


def _sample_modeling_df(n_rows: int = 20) -> pd.DataFrame:
    """Create a small synthetic DataFrame for modeling unit tests."""
    crops = ["wheat", "potatoes", "maize", "cassava"]
    areas = ["india", "brazil", "france", "belgium"]
    rows = []
    for i in range(n_rows):
        crop = crops[i % len(crops)]
        base_yield = 150000.0 if crop in ("potatoes", "cassava") else 25000.0
        rows.append(
            {
                "area": areas[i % len(areas)],
                "item": crop,
                "year": 1995 + (i % 15),
                "average_rain_fall_mm_per_year": 600.0 + i * 35.0,
                "pesticides_tonnes": 1000.0 + i * 500.0,
                "avg_temp": 12.0 + (i % 12),
                "hg/ha_yield": base_yield + i * 400.0,
            }
        )
    return pd.DataFrame(rows)


def test_load_modeling_data_reads_valid_csv(tmp_path: Path) -> None:
    """load_modeling_data should load a valid CSV with required columns."""
    csv_path = tmp_path / "clean.csv"
    _sample_modeling_df().to_csv(csv_path, index=False)

    df = load_modeling_data(csv_path)

    assert len(df) == 20


def test_load_modeling_data_raises_on_missing_file(tmp_path: Path) -> None:
    """load_modeling_data should raise FileNotFoundError if absent."""
    with pytest.raises(FileNotFoundError):
        load_modeling_data(tmp_path / "missing.csv")


def test_split_features_target_respects_test_size() -> None:
    """split_features_target should create deterministic 80/20 splits."""
    df = _sample_modeling_df(20)

    x_train, x_test, y_train, y_test = split_features_target(
        df, test_size=0.2, random_state=42
    )

    assert len(x_train) == 16
    assert len(x_test) == 4
    assert len(y_train) == 16
    assert len(y_test) == 4


def test_split_features_target_rejects_invalid_test_size() -> None:
    """split_features_target should reject test_size outside (0, 1)."""
    df = _sample_modeling_df(10)

    with pytest.raises(ValueError):
        split_features_target(df, test_size=1.2)


def test_train_and_evaluate_model_returns_metrics_and_preds() -> None:
    """train_and_evaluate_model should fit pipeline and return metrics."""
    df = _sample_modeling_df(20)
    x_train, x_test, y_train, y_test = split_features_target(df)

    pipeline, metrics, preds = train_and_evaluate_model(
        "Random Forest",
        RandomForestRegressor(n_estimators=10, random_state=42),
        x_train,
        x_test,
        y_train,
        y_test,
    )

    assert metrics.model_name == "Random Forest"
    assert len(preds) == len(y_test)
    assert metrics.rmse >= 0.0
    assert metrics.mae >= 0.0
    importances = extract_feature_importances(pipeline, top_n=5)
    assert len(importances) == 5


def test_extract_feature_importances_raises_for_linear_model() -> None:
    """extract_feature_importances should fail clearly on linear models."""
    df = _sample_modeling_df(20)
    x_train, x_test, y_train, y_test = split_features_target(df)
    pipeline, _, _ = train_and_evaluate_model(
        "Ridge", Ridge(), x_train, x_test, y_train, y_test
    )

    with pytest.raises(AttributeError):
        extract_feature_importances(pipeline)


def test_run_modeling_pipeline_generates_metrics_and_charts(
    tmp_path: Path,
) -> None:
    """run_modeling_pipeline should compare models and save 3 PNG charts."""
    csv_path = tmp_path / "clean.csv"
    _sample_modeling_df(32).to_csv(csv_path, index=False)
    fig_dir = tmp_path / "figures"

    artifacts = run_modeling_pipeline(
        data_path=csv_path,
        figures_dir=fig_dir,
        n_estimators=10,
        random_state=42,
    )

    assert len(artifacts.comparison_df) == 4
    assert len(artifacts.figure_paths) == 3
    for path in artifacts.figure_paths.values():
        assert path.is_file()
        assert path.stat().st_size > 0
