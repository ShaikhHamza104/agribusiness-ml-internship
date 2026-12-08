"""Generate the Week 1 technical report (.docx) from cleaned agribusiness data."""

from __future__ import annotations

import logging
from pathlib import Path

from docx.document import Document as DocumentType
import pandas as pd

from src.data_cleaning import (
    PROCESSED_DATA_DIR,
    ROOT_PATH,
    clean_pesticides,
    clean_rainfall,
    clean_temperature,
    clean_yield,
    read_csv,
    run_pipeline,
    summarize_numeric_features,
    summarize_per_crop_outliers,
    summarize_scaling_comparison,
)
from src.utils import (
    add_body_paragraph,
    add_bullet_points,
    add_dataframe_table,
    add_section_heading,
    create_report_document,
    save_document,
)

logger = logging.getLogger(__name__)
DEFAULT_REPORT_PATH: Path = ROOT_PATH / "reports" / "week1_report.docx"


def _build_audit_comparison_table() -> pd.DataFrame:
    """Compute before/after row and column counts across all raw source tables."""
    raw_pest = read_csv("pesticides.csv")
    raw_rain = read_csv("rainfall.csv")
    raw_temp = read_csv("temp.csv")
    raw_yield = read_csv("yield.csv")
    raw_premerged = read_csv("yield_df.csv")

    clean_pest = clean_pesticides(raw_pest)
    clean_rain = clean_rainfall(raw_rain)
    clean_t = clean_temperature(raw_temp)
    clean_y = clean_yield(raw_yield)

    return pd.DataFrame(
        [
            {
                "Table": "pesticides.csv",
                "Raw Shape": f"{len(raw_pest):,} x {raw_pest.shape[1]}",
                "Cleaned Shape": f"{len(clean_pest):,} x {clean_pest.shape[1]}",
                "Key": "(area, year)",
                "Main Action": "Dropped 4 constant cols; removed 2 zero rows (1994)",
            },
            {
                "Table": "rainfall.csv",
                "Raw Shape": f"{len(raw_rain):,} x {raw_rain.shape[1]}",
                "Cleaned Shape": f"{len(clean_rain):,} x {clean_rain.shape[1]}",
                "Key": "(area, year)",
                "Main Action": "Fixed ' Area'; coerced '..'; dropped 780 missing rows",
            },
            {
                "Table": "temp.csv",
                "Raw Shape": f"{len(raw_temp):,} x {raw_temp.shape[1]}",
                "Cleaned Shape": f"{len(clean_t):,} x {clean_t.shape[1]}",
                "Key": "(area, year)",
                "Main Action": "Deduped; kept 1990+; averaged multi-station readings",
            },
            {
                "Table": "yield.csv",
                "Raw Shape": f"{len(raw_yield):,} x {raw_yield.shape[1]}",
                "Cleaned Shape": f"{len(clean_y):,} x {clean_y.shape[1]}",
                "Key": "(area, item, year)",
                "Main Action": "Kept 1990-2013; dropped 8 ID cols & 8 rows <= 0",
            },
            {
                "Table": "yield_df.csv",
                "Raw Shape": f"{len(raw_premerged):,} x {raw_premerged.shape[1]}",
                "Cleaned Shape": "Excluded",
                "Key": "(area, item, year)",
                "Main Action": "Subset of yield.csv with 2,310 dups & station fan-out",
            },
        ]
    )


def _build_challenges_table() -> pd.DataFrame:
    """Return a structured summary of data quality issues and fixes."""
    return pd.DataFrame(
        [
            {
                "Challenge": "Incomplete pre-merged file (yield_df.csv)",
                "Impact": "Only 13,130 unique keys (101 countries) + 2,310 exact dups",
                "Solution": "Rebuilt from 4 raw tables -> 15,794 rows & 119 countries",
            },
            {
                "Challenge": "Mismatched country names across sources",
                "Impact": "Major producers (China, USA, Russia, Vietnam) dropped",
                "Solution": "Added 31-country AREA_MAPPING lookup before grouping",
            },
            {
                "Challenge": "Multiple temp readings per country-year",
                "Impact": "Row multiplication (fan-out) when merging on (area, year)",
                "Solution": "Averaged temp per (area, year) & enforced many_to_one",
            },
            {
                "Challenge": "Disguised missing values ('..', 0.0, <= 0)",
                "Impact": "Rainfall parsed as text; invalid zeros skewed distributions",
                "Solution": (
                    "Coerced '..' to NaN; masked <= 0 yields & pesticides"
                ),
            },
            {
                "Challenge": "Leading space in rainfall header (' Area')",
                "Impact": "Join key mismatch on 'area' column",
                "Solution": "Stripped whitespace before snake_case conversion",
            },
        ]
    )


def _add_overview_and_methodology(
    doc: DocumentType, master_df: pd.DataFrame, audit_df: pd.DataFrame
) -> None:
    """Populate Section 1 (Overview) and Section 2 (Cleaning Workflow)."""
    add_section_heading(doc, "1. Dataset Overview & Collection", level=1)
    add_body_paragraph(
        doc,
        (
            "This report documents Week 1 data collection, cleaning, and "
            "preprocessing for the Agribusiness ML Internship. We used the public "
            "Kaggle Crop Yield Prediction Dataset, combining agricultural records "
            "from FAOSTAT (crop yields and pesticide usage) with climate data from "
            "the World Bank (annual rainfall) and Berkeley Earth (temperature)."
        ),
    )
    add_bullet_points(
        doc,
        [
            (
                f"Final cleaned panel: {len(master_df):,} rows x "
                f"{master_df.shape[1]} columns (1990-2013)."
            ),
            (
                f"Coverage: {master_df['area'].nunique()} countries and "
                f"{master_df['item'].nunique()} staple crops."
            ),
            "Data quality: 0 missing values, 0 duplicate (area, item, year) keys.",
            (
                "Gain over pre-merged yield_df.csv: +2,664 unique rows (+20.3%) "
                "and +18 countries recovered."
            ),
        ],
    )

    add_section_heading(doc, "2. Cleaning & Preprocessing Methodology", level=1)
    add_body_paragraph(
        doc,
        (
            "All reusable cleaning functions live in src/data_cleaning.py and are "
            "verified by unit tests in tests/test_data_cleaning.py. Raw files in "
            "data/raw/ remain read-only."
        ),
    )
    add_dataframe_table(
        doc, audit_df, caption="Table 1: Raw vs. Cleaned Source Tables"
    )
    add_bullet_points(
        doc,
        [
            "Standardized all column names to lowercase snake_case and trimmed text.",
            (
                "Filtered yield.csv (1961-2016) and temp.csv (1743-2013) to their "
                "shared 1990-2013 overlap, removing 1,377 pre-1990 temperature nulls."
            ),
            (
                "Dropped 780 missing rainfall rows (774 blanks + 6 '..' strings across "
                "25 empty micro-territories and Bahamas 1985-1991) instead of guessing."
            ),
            (
                "Joined all four cleaned tables on (area, year) with strict "
                "validate='many_to_one' checks -> cleaned_crop_yield.csv."
            ),
        ],
    )


def _add_challenges_and_stats(
    doc: DocumentType, master_df: pd.DataFrame
) -> None:
    """Populate Section 3 (Challenges), Section 4 (Outliers/Scaling), and Section 5."""
    add_section_heading(doc, "3. Challenges & Solutions", level=1)
    add_dataframe_table(
        doc,
        _build_challenges_table(),
        caption="Table 2: Key Data Quality Issues and Fixes",
    )

    add_section_heading(doc, "4. Outlier Analysis & Scaling Readiness", level=1)
    add_body_paragraph(
        doc,
        (
            "Because root crops (potatoes, cassava) naturally yield 6x to 12x more "
            "per hectare than cereals (wheat, sorghum), evaluating yield outliers "
            "globally flags 1,013 rows (6.4%). Checking IQR bounds per crop cuts "
            "flagged rows to 476 (3.0%). Extreme values reflect real agricultural "
            "scale—for example, Belgium/New Zealand potato yields (~500,000 hg/ha) "
            "and China Mainland total pesticide use (1,806,000 tonnes)—so all valid "
            "records are retained without artificial clipping."
        ),
    )
    add_dataframe_table(
        doc,
        summarize_per_crop_outliers(master_df),
        caption="Table 3: Per-Crop Yield Distribution and 1.5*IQR Bounds",
    )

    add_body_paragraph(
        doc,
        (
            "To keep Week 2 exploratory charts readable in real physical units and "
            "prevent data leakage in Week 3, data/processed/cleaned_crop_yield.csv "
            "is stored unscaled. Table 4 verifies StandardScaler and MinMaxScaler "
            "behavior; in Week 3, scalers will be fit strictly inside a Pipeline "
            "after train_test_split."
        ),
    )
    add_dataframe_table(
        doc,
        summarize_scaling_comparison(master_df),
        caption="Table 4: Feature Normalization & Scaling Verification",
    )

    add_section_heading(doc, "5. Statistical Summary & Dataset Sample", level=1)
    add_dataframe_table(
        doc,
        summarize_numeric_features(master_df),
        caption="Table 5: Cleaned Dataset Descriptive Statistics (n = 15,794)",
    )
    add_dataframe_table(
        doc,
        master_df.round(2),
        max_rows=15,
        caption="Table 6: First 15 Rows of cleaned_crop_yield.csv",
    )


def generate_week1_report(output_path: Path = DEFAULT_REPORT_PATH) -> Path:
    """Build and save the Week 1 technical report Word document.

    Args:
        output_path: Output ``.docx`` path. Defaults to reports/week1_report.docx.

    Returns:
        Path to the generated Word document.
    """
    cleaned_path = PROCESSED_DATA_DIR / "cleaned_crop_yield.csv"
    if cleaned_path.is_file():
        master_df = pd.read_csv(cleaned_path)
    else:
        master_df = run_pipeline("cleaned_crop_yield.csv")

    audit_df = _build_audit_comparison_table()
    doc = create_report_document(
        title="Week 1 Technical Report: Data Collection & Preprocessing",
        subtitle=(
            "Agribusiness ML Internship | Kaggle FAOSTAT, World Bank & "
            "Berkeley Earth Crop Yield Dataset"
        ),
    )
    _add_overview_and_methodology(doc, master_df, audit_df)
    _add_challenges_and_stats(doc, master_df)
    return save_document(doc, output_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    saved = generate_week1_report()
    logger.info("Week 1 report ready at %s", saved)
