"""Model training, validation, and evaluation functions for Week 3."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.tree import DecisionTreeRegressor

from src.data_cleaning import PROCESSED_DATA_DIR, ROOT_PATH

matplotlib.use("Agg")

logger = logging.getLogger(__name__)

CLEANED_DATA_PATH: Path = PROCESSED_DATA_DIR / "cleaned_crop_yield.csv"
FIGURES_DIR: Path = ROOT_PATH / "reports" / "figures"

TARGET_COLUMN: str = "hg/ha_yield"
CATEGORICAL_FEATURES: tuple[str, ...] = ("area", "item")
NUMERIC_FEATURES: tuple[str, ...] = (
    "year",
    "average_rain_fall_mm_per_year",
    "pesticides_tonnes",
    "avg_temp",
)
ALL_FEATURES: tuple[str, ...] = (*CATEGORICAL_FEATURES, *NUMERIC_FEATURES)


@dataclass(frozen=True, slots=True)
class ModelMetrics:
    """Evaluation metrics for a fitted regression pipeline."""

    model_name: str
    r2: float
    rmse: float
    mae: float


@dataclass(frozen=True, slots=True)
class ModelingArtifacts:
    """Container holding Week 3 model comparison, best pipeline, and charts."""

    comparison_df: pd.DataFrame
    best_model_name: str
    best_pipeline: Pipeline
    feature_importances: pd.DataFrame
    y_test: pd.Series
    y_pred: np.ndarray
    figure_paths: dict[str, Path]


def load_modeling_data(path: Path = CLEANED_DATA_PATH) -> pd.DataFrame:
    """Load the cleaned dataset and validate required modeling columns.

    Args:
        path: Path to ``cleaned_crop_yield.csv``.

    Returns:
        Validated DataFrame ready for feature/target splitting.

    Raises:
        FileNotFoundError: If the dataset file does not exist.
        ValueError: If the DataFrame is empty or contains missing values.
        KeyError: If any required feature or target column is missing.
    """
    if not path.is_file():
        raise FileNotFoundError(f"Cleaned dataset not found: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError("Modeling dataset must not be empty.")

    required = (*ALL_FEATURES, TARGET_COLUMN)
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required modeling columns: {missing}")

    if df.loc[:, list(required)].isna().any().any():
        raise ValueError("Modeling dataset contains unexpected missing values.")

    logger.info("Loaded modeling dataset: %s", df.shape)
    return df


def split_features_target(
    df: pd.DataFrame,
    *,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split dataset into train and test sets before any scaling or encoding.

    Args:
        df: Cleaned panel DataFrame.
        test_size: Fraction of rows reserved for the test set.
        random_state: Deterministic random seed.

    Returns:
        Tuple of ``(X_train, X_test, y_train, y_test)``.

    Raises:
        ValueError: If ``test_size`` is outside ``(0, 1)``.
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size must be between 0 and 1, got {test_size}.")

    work = df.copy()
    features = work.loc[:, list(ALL_FEATURES)]
    target = work[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
    )
    logger.info(
        "Split data: train=%d rows, test=%d rows",
        len(x_train),
        len(x_test),
    )
    return x_train, x_test, y_train, y_test


def build_preprocessor() -> ColumnTransformer:
    """Create a leak-free ColumnTransformer for numeric and categorical inputs.

    Returns:
        Unfitted ``ColumnTransformer`` using ``RobustScaler`` for numeric
        columns and ``OneHotEncoder`` for ``area`` and ``item``.
    """
    return ColumnTransformer(
        transformers=[
            ("num", RobustScaler(), list(NUMERIC_FEATURES)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                list(CATEGORICAL_FEATURES),
            ),
        ]
    )


def train_and_evaluate_model(
    model_name: str,
    estimator: BaseEstimator,
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[Pipeline, ModelMetrics, np.ndarray]:
    """Fit a preprocessing + estimator Pipeline and evaluate on the test set.

    Args:
        model_name: Human-readable estimator label.
        estimator: Unfitted scikit-learn regressor.
        x_train: Training feature DataFrame.
        x_test: Test feature DataFrame.
        y_train: Training target Series.
        y_test: Test target Series.

    Returns:
        Tuple of ``(fitted_pipeline, metrics, test_predictions)``.
    """
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("regressor", estimator),
        ]
    )
    pipeline.fit(x_train, y_train)
    preds = np.asarray(pipeline.predict(x_test), dtype=np.float64)

    metrics = ModelMetrics(
        model_name=model_name,
        r2=round(float(r2_score(y_test, preds)), 4),
        rmse=round(float(root_mean_squared_error(y_test, preds)), 2),
        mae=round(float(mean_absolute_error(y_test, preds)), 2),
    )
    logger.info(
        "%s -> R2=%.4f | RMSE=%.2f | MAE=%.2f",
        model_name,
        metrics.r2,
        metrics.rmse,
        metrics.mae,
    )
    return pipeline, metrics, preds


def extract_feature_importances(
    pipeline: Pipeline, *, top_n: int = 12
) -> pd.DataFrame:
    """Extract top feature importances from a fitted tree-based Pipeline.

    Args:
        pipeline: Fitted ``Pipeline`` with ``preprocessor`` and ``regressor``.
        top_n: Number of highest-importance encoded features to return.

    Returns:
        DataFrame with ``feature`` and ``importance`` columns.

    Raises:
        AttributeError: If the regressor does not expose ``feature_importances_``.
    """
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    regressor = pipeline.named_steps["regressor"]
    if not hasattr(regressor, "feature_importances_"):
        raise AttributeError(
            "Selected regressor does not expose feature_importances_."
        )

    feature_names = preprocessor.get_feature_names_out()
    importances = np.asarray(regressor.feature_importances_, dtype=np.float64)

    clean_names = [
        name.replace("num__", "").replace("cat__", "") for name in feature_names
    ]
    df = pd.DataFrame(
        {"feature": clean_names, "importance": importances.round(4)}
    )
    return (
        df.sort_values("importance", ascending=False)
        .head(top_n)
        .reset_index(drop=True)
    )


def plot_model_comparison(
    comparison_df: pd.DataFrame, output_path: Path
) -> Path:
    """Save a 2-panel comparison chart of test R2 and RMSE across models."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = comparison_df.sort_values("r2", ascending=True)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.4))
    try:
        axes[0].barh(ordered["model_name"], ordered["r2"], color="#2D6A4F")
        axes[0].set_title("Test Set R2 Score (Higher is Better)", fontsize=11)
        axes[0].set_xlabel("R2 Score")
        axes[0].set_xlim(0.0, 1.05)
        axes[0].grid(axis="x", linestyle="--", alpha=0.4)

        axes[1].barh(ordered["model_name"], ordered["rmse"], color="#40916C")
        axes[1].set_title("Test Set RMSE in hg/ha (Lower is Better)", fontsize=11)
        axes[1].set_xlabel("RMSE (hg/ha)")
        axes[1].grid(axis="x", linestyle="--", alpha=0.4)

        fig.suptitle(
            "Week 3 Model Comparison on Unseen 20% Test Set",
            fontsize=12.5,
            fontweight="bold",
            y=1.03,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    logger.info("Saved model comparison chart to %s", output_path)
    return output_path


def plot_actual_vs_predicted(
    y_test: pd.Series,
    y_pred: np.ndarray,
    output_path: Path,
    *,
    model_name: str = "Random Forest",
) -> Path:
    """Save a 2-panel diagnostic plot of actual vs. predicted and residuals."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    y_true = y_test.to_numpy(dtype=np.float64)
    residuals = y_true - y_pred
    max_val = float(max(y_true.max(), y_pred.max()))

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))
    try:
        axes[0].scatter(y_true, y_pred, alpha=0.25, s=14, color="#2D6A4F")
        axes[0].plot(
            [0.0, max_val], [0.0, max_val], "r--", linewidth=1.6, label="Ideal"
        )
        axes[0].set_title(f"{model_name}: Actual vs. Predicted", fontsize=11)
        axes[0].set_xlabel("Actual Yield (hg/ha)")
        axes[0].set_ylabel("Predicted Yield (hg/ha)")
        axes[0].legend()
        axes[0].grid(True, linestyle="--", alpha=0.35)

        axes[1].hist(residuals, bins=40, color="#40916C", edgecolor="white")
        axes[1].axvline(0.0, color="red", linestyle="--", linewidth=1.5)
        axes[1].set_title(
            "Test Residual Distribution (Actual - Predicted)", fontsize=11
        )
        axes[1].set_xlabel("Residual Error (hg/ha)")
        axes[1].set_ylabel("Count")
        axes[1].grid(axis="y", linestyle="--", alpha=0.35)

        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    logger.info("Saved diagnostic plot to %s", output_path)
    return output_path


def plot_feature_importances(
    importance_df: pd.DataFrame, output_path: Path
) -> Path:
    """Save a horizontal bar chart of the top model feature importances."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ordered = importance_df.sort_values("importance", ascending=True)

    fig, ax = plt.subplots(figsize=(9.0, 5.0))
    try:
        ax.barh(ordered["feature"], ordered["importance"], color="#1B4332")
        ax.set_title(
            "Top Feature Importances (Random Forest Regressor)",
            fontsize=12,
            fontweight="bold",
        )
        ax.set_xlabel("Relative Importance")
        ax.set_ylabel("Feature")
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    logger.info("Saved feature importance chart to %s", output_path)
    return output_path


def run_modeling_pipeline(
    data_path: Path = CLEANED_DATA_PATH,
    figures_dir: Path = FIGURES_DIR,
    *,
    n_estimators: int = 150,
    random_state: int = 42,
) -> ModelingArtifacts:
    """Execute Week 3 training, evaluation, and diagnostic chart generation.

    Args:
        data_path: Path to cleaned CSV dataset.
        figures_dir: Output directory for saved 300 DPI PNG figures.
        n_estimators: Number of trees for RandomForestRegressor.
        random_state: Deterministic random seed.

    Returns:
        ModelingArtifacts containing comparison metrics, best pipeline, and charts.
    """
    df = load_modeling_data(data_path)
    x_train, x_test, y_train, y_test = split_features_target(
        df, test_size=0.2, random_state=random_state
    )

    candidates: dict[str, BaseEstimator] = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Decision Tree": DecisionTreeRegressor(random_state=random_state),
        "HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=300, random_state=random_state
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=n_estimators, random_state=random_state, n_jobs=-1
        ),
    }

    metrics_rows: list[dict[str, object]] = []
    fitted_runs: dict[str, tuple[Pipeline, ModelMetrics, np.ndarray]] = {}
    for name, est in candidates.items():
        pipe, metrics, preds = train_and_evaluate_model(
            name, est, x_train, x_test, y_train, y_test
        )
        fitted_runs[name] = (pipe, metrics, preds)
        metrics_rows.append(
            {
                "model_name": metrics.model_name,
                "r2": metrics.r2,
                "rmse": metrics.rmse,
                "mae": metrics.mae,
            }
        )

    comparison_df = (
        pd.DataFrame(metrics_rows)
        .sort_values("r2", ascending=False)
        .reset_index(drop=True)
    )
    best_name = str(comparison_df.loc[0, "model_name"])
    best_pipeline, _, best_preds = fitted_runs[best_name]
    importance_df = extract_feature_importances(best_pipeline, top_n=12)

    figure_paths = {
        "model_comparison": plot_model_comparison(
            comparison_df, figures_dir / "week3_model_comparison.png"
        ),
        "actual_vs_predicted": plot_actual_vs_predicted(
            y_test,
            best_preds,
            figures_dir / "week3_actual_vs_predicted.png",
            model_name=best_name,
        ),
        "feature_importances": plot_feature_importances(
            importance_df, figures_dir / "week3_feature_importances.png"
        ),
    }

    return ModelingArtifacts(
        comparison_df=comparison_df,
        best_model_name=best_name,
        best_pipeline=best_pipeline,
        feature_importances=importance_df,
        y_test=y_test,
        y_pred=best_preds,
        figure_paths=figure_paths,
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    artifacts = run_modeling_pipeline()
    logger.info(
        "Best model: %s | Charts saved: %d",
        artifacts.best_model_name,
        len(artifacts.figure_paths),
    )
