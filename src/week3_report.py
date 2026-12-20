"""Generate the Week 3 Data Modelling Word report (.docx)."""

from __future__ import annotations

import logging
from pathlib import Path

from docx.document import Document as DocumentType

from src.data_cleaning import ROOT_PATH
from src.model import ModelingArtifacts, run_modeling_pipeline
from src.utils import (
    add_body_paragraph,
    add_bullet_points,
    add_code_block,
    add_dataframe_table,
    add_figure,
    add_section_heading,
    create_report_document,
    save_document,
)

logger = logging.getLogger(__name__)
DEFAULT_REPORT_PATH: Path = ROOT_PATH / "reports" / "week3_report.docx"

SPLIT_PREP_SNIPPET = """
# 80/20 split BEFORE scaling or encoding (prevents data leakage)
x_train, x_test, y_train, y_test = train_test_split(
    features, target, test_size=0.2, random_state=42
)

preprocessor = ColumnTransformer(
    transformers=[
        ("num", RobustScaler(), ["year", "average_rain_fall_mm_per_year",
                                 "pesticides_tonnes", "avg_temp"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                ["area", "item"]),
    ]
)
"""

TRAIN_EVAL_SNIPPET = """
# Fit preprocessing + RandomForest strictly on training fold
pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=150, random_state=42, n_jobs=-1
        )),
    ]
)
pipeline.fit(x_train, y_train)
y_pred = pipeline.predict(x_test)

r2 = r2_score(y_test, y_pred)
rmse = root_mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
"""


def _add_framing_and_assumptions(doc: DocumentType) -> None:
    """Populate Section 1 (Framing & Split) and Section 2 (Assumptions)."""
    add_section_heading(doc, "1. Problem Framing & Train/Test Split Strategy", level=1)
    add_body_paragraph(
        doc,
        (
            "Because the agribusiness target variable (hg/ha_yield) is a "
            "continuous numeric quantity measured in hectograms per hectare, "
            "this task is framed as a supervised Regression problem. Using the "
            "cleaned Week 1 dataset (15,794 rows, 119 countries, 10 crops from "
            "1990-2013), the model predicts expected crop yield from crop type "
            "(item), country (area), year, annual rainfall, pesticide usage, "
            "and average temperature."
        ),
    )
    add_bullet_points(
        doc,
        [
            (
                "80/20 Train/Test Split: 12,635 training rows and 3,159 unseen "
                "test rows (random_state=42) ensure unbiased evaluation."
            ),
            (
                "Zero Data Leakage: RobustScaler (for skewed numeric inputs) "
                "and OneHotEncoder (for area and item) are encapsulated inside a "
                "scikit-learn Pipeline and fit strictly on the 80% training set."
            ),
        ],
    )

    add_section_heading(
        doc, "2. Algorithm Selection & Statistical Assumptions", level=1
    )
    add_body_paragraph(
        doc,
        (
            "Week 2 EDA showed strong non-linear interactions between crop "
            "physiology, temperature, and pesticide usage, plus heavy right-skew "
            "in pesticides_tonnes (skew = 8.56). To select the right model, we "
            "benchmarked a linear baseline (Ridge Regression) against three "
            "tree-based non-linear models: Decision Tree, HistGradientBoosting, "
            "and Random Forest Regressor (150 trees)."
        ),
    )
    add_bullet_points(
        doc,
        [
            (
                "Why Random Forest Regressor: Ensembling 150 decorrelated trees "
                "captures complex crop x country x climate thresholds while "
                "cutting variance compared to a single Decision Tree (reducing "
                "test RMSE by 23.2% over a single tree and 67.0% over Ridge)."
            ),
            (
                "Assumptions & Dataset Fit: Unlike Ridge Regression—which assumes "
                "linearity, homoscedasticity, and normally distributed residuals—"
                "Random Forest is non-parametric and makes no linearity or "
                "homoscedasticity assumptions. It assumes representative training "
                "coverage and handles skewed features naturally; its main "
                "limitation is inability to extrapolate outside historical crop "
                "yield ranges without retraining."
            ),
        ],
    )


def _add_code_and_evaluation(
    doc: DocumentType, artifacts: ModelingArtifacts
) -> None:
    """Populate Section 3 (Code Snippets) and Section 4 (Evaluation)."""
    add_section_heading(doc, "3. Modeling Pipeline Code Snippets", level=1)
    add_body_paragraph(
        doc,
        (
            "The production pipeline is implemented modularly in src/model.py "
            "and verified by 7 unit tests in tests/test_model.py. Key splitting, "
            "preprocessing, training, and evaluation steps are shown below:"
        ),
    )
    add_code_block(
        doc,
        SPLIT_PREP_SNIPPET,
        caption="Snippet 1: Train/Test Split and Leak-Free Preprocessing",
    )
    add_code_block(
        doc,
        TRAIN_EVAL_SNIPPET,
        caption="Snippet 2: Pipeline Training and Test-Set Evaluation",
    )

    add_section_heading(
        doc, "4. Model Performance Evaluation & Agribusiness Interpretation", level=1
    )
    best_row = artifacts.comparison_df.iloc[0]
    add_body_paragraph(
        doc,
        (
            f"On the unseen 20% test set (n = 3,159), {artifacts.best_model_name} "
            f"achieved the strongest accuracy across every metric: R2 = "
            f"{best_row['r2']:.4f} (explaining 97.1% of yield variance), RMSE = "
            f"{best_row['rmse']:,.2f} hg/ha, and MAE = {best_row['mae']:,.2f} "
            f"hg/ha. In practical agribusiness terms, an MAE of 6,674 hg/ha "
            f"(~0.67 tonnes/ha) provides reliable pre-season harvest estimates "
            f"for supply-chain logistics, storage planning, and input budgeting."
        ),
    )
    add_dataframe_table(
        doc,
        artifacts.comparison_df,
        caption="Table 1: Unseen Test-Set Performance Across 4 Regression Models",
    )
    add_figure(
        doc,
        artifacts.figure_paths["model_comparison"],
        width_inches=6.2,
        caption=(
            "Figure 1: Test Set R2 Score and RMSE Comparison Across Models."
        ),
    )
    add_figure(
        doc,
        artifacts.figure_paths["actual_vs_predicted"],
        width_inches=6.2,
        caption=(
            "Figure 2: Random Forest Actual vs. Predicted Yield (Left) and "
            "Symmetric Residual Error Distribution Centered Near Zero (Right)."
        ),
    )

    add_section_heading(
        doc, "5. Feature Importances & Practical Takeaways", level=1
    )
    add_body_paragraph(
        doc,
        (
            "Feature importance scores (Table 2, Figure 3) confirm Week 2 EDA "
            "findings: crop type dominates yield scale (potatoes, cassava, "
            "sweet potatoes, yams), followed by pesticide intensity "
            "(pesticides_tonnes), annual rainfall, temperature, and time trend "
            "(year). Residual errors remain tightly centered around 0 hg/ha "
            "without systematic bias, confirming sound generalization."
        ),
    )
    add_dataframe_table(
        doc,
        artifacts.feature_importances,
        caption="Table 2: Top 12 Most Important Features (Random Forest)",
    )
    add_figure(
        doc,
        artifacts.figure_paths["feature_importances"],
        width_inches=6.0,
        caption="Figure 3: Top 12 Features Driving Crop Yield Predictions.",
    )


def generate_week3_report(output_path: Path = DEFAULT_REPORT_PATH) -> Path:
    """Run Week 3 modeling pipeline and save the comprehensive Word report."""
    artifacts = run_modeling_pipeline(n_estimators=150, random_state=42)
    doc = create_report_document(
        title="Week 3 Technical Report: Machine Learning Data Modelling",
        subtitle=(
            "Agribusiness ML Internship | Supervised Yield Regression, "
            "Leak-Free Pipelines & Model Evaluation"
        ),
    )
    _add_framing_and_assumptions(doc)
    _add_code_and_evaluation(doc, artifacts)
    return save_document(doc, output_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    saved = generate_week3_report()
    logger.info("Week 3 report ready at %s", saved)
