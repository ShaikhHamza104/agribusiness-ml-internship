"""Generate the Week 1 technical report (.docx) from cleaned agribusiness data."""

from __future__ import annotations

import logging
from pathlib import Path

from docx.document import Document as DocumentType
import matplotlib
import matplotlib.pyplot as plt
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
    add_figure,
    add_section_heading,
    create_report_document,
    save_document,
)

matplotlib.use("Agg")

logger = logging.getLogger(__name__)
FIGURES_DIR: Path = ROOT_PATH / "reports" / "figures"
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


def _plot_crop_yield_overview(master_df: pd.DataFrame, output_path: Path) -> Path:
    """Save a high-resolution horizontal bar chart of median yield by crop."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    summary = (
        master_df.groupby("item")["hg/ha_yield"]
        .median()
        .sort_values(ascending=True)
    )

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    try:
        bars = ax.barh(
            summary.index.tolist(),
            summary.to_numpy(dtype=float),
            color="#2D6A4F",
        )
        ax.set_title(
            "Preliminary Finding: Median Crop Yield Across 10 Staple Crops (1990-2013)",
            fontsize=12,
            fontweight="bold",
            pad=10,
        )
        ax.set_xlabel("Median Yield (hg/ha)", fontsize=10)
        ax.set_ylabel("Crop Type (Item)", fontsize=10)
        ax.grid(axis="x", linestyle="--", alpha=0.4)
        ax.set_xlim(0, float(summary.max()) * 1.18)

        for bar in bars:
            width = float(bar.get_width())
            ax.text(
                width + 2500.0,
                bar.get_y() + bar.get_height() / 2.0,
                f"{width:,.0f}",
                va="center",
                fontsize=8.5,
            )

        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def _plot_climate_and_trend_overview(
    master_df: pd.DataFrame, output_path: Path
) -> Path:
    """Save a 2-panel preliminary chart of temperature bands and 1990-2013 trend."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_df = master_df.copy()
    temp_df["temp_band"] = pd.cut(
        temp_df["avg_temp"],
        bins=[-10.0, 10.0, 20.0, 25.0, 40.0],
        labels=["<10 C", "10-20 C", "20-25 C", ">25 C"],
    )
    band_means = (
        temp_df.groupby("temp_band", observed=True)["hg/ha_yield"].mean()
    )
    yearly_means = temp_df.groupby("year")["hg/ha_yield"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.2))
    try:
        axes[0].bar(
            band_means.index.astype(str),
            band_means.to_numpy(dtype=float),
            color="#40916C",
        )
        axes[0].set_title(
            "Mean Yield by Temperature Band", fontsize=11, fontweight="bold"
        )
        axes[0].set_xlabel("Average Annual Temperature", fontsize=9.5)
        axes[0].set_ylabel("Mean Yield (hg/ha)", fontsize=9.5)
        axes[0].grid(axis="y", linestyle="--", alpha=0.4)

        axes[1].plot(
            yearly_means.index,
            yearly_means.to_numpy(dtype=float),
            marker="o",
            linewidth=2.0,
            color="#1B4332",
        )
        axes[1].set_title(
            "Global Mean Yield Trend (1990-2013)",
            fontsize=11,
            fontweight="bold",
        )
        axes[1].set_xlabel("Year", fontsize=9.5)
        axes[1].set_ylabel("Mean Yield (hg/ha)", fontsize=9.5)
        axes[1].grid(True, linestyle="--", alpha=0.4)

        fig.suptitle(
            "Preliminary Climate & Temporal Patterns in Cleaned Dataset",
            fontsize=12.5,
            fontweight="bold",
            y=1.03,
        )
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    return output_path


def _add_agribusiness_relevance(
    doc: DocumentType, master_df: pd.DataFrame
) -> None:
    """Populate Section 1 covering agribusiness relevance and dataset scope."""
    add_section_heading(doc, "1. Agribusiness Context & Dataset Relevance", level=1)
    add_body_paragraph(
        doc,
        (
            "Modern agribusiness relies on accurate yield forecasting to manage "
            "food security, optimize chemical input budgets, and plan regional "
            "supply chains under changing weather conditions. This Week 1 report "
            "collects, audits, cleans, and integrates global agricultural and "
            "climate data from the Kaggle Crop Yield Prediction Dataset—combining "
            "FAOSTAT crop yields and pesticide records with World Bank annual "
            "rainfall and Berkeley Earth land temperatures."
        ),
    )
    add_body_paragraph(
        doc,
        (
            "Each variable in the cleaned panel directly supports practical "
            "agribusiness decision-making: crop yield (hg/ha_yield) measures land "
            "productivity across 10 staple food crops; pesticide usage "
            "(pesticides_tonnes) tracks national crop-protection intensity and "
            "input costs; and rainfall (average_rain_fall_mm_per_year) plus "
            "temperature (avg_temp) quantify drought, heat-stress, and climate "
            "exposure across 119 countries from 1990 to 2013."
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
                f"Global coverage: {master_df['area'].nunique()} countries and "
                f"{master_df['item'].nunique()} staple crops with 0 missing values."
            ),
            (
                "Data recovery gain: +2,664 unique rows (+20.3%) and +18 countries "
                "(including China Mainland, USA, Russia, and Vietnam) compared to "
                "the pre-merged yield_df.csv file."
            ),
        ],
    )


def _add_cleaning_and_challenges(
    doc: DocumentType, audit_df: pd.DataFrame
) -> None:
    """Populate Section 2 (Methodology) and Section 3 (Challenges & Fixes)."""
    add_section_heading(doc, "2. Cleaning & Preprocessing Methodology", level=1)
    add_body_paragraph(
        doc,
        (
            "Rather than trusting Kaggle's pre-merged yield_df.csv, we audited "
            "all five raw CSVs and rebuilt the panel from the four primary "
            "source tables using modular Python functions in src/data_cleaning.py "
            "(verified by 17 unit tests in tests/test_data_cleaning.py). Raw "
            "files in data/raw/ remain strictly read-only."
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
                "shared 1990-2013 overlap, clearing 1,377 pre-1990 temperature nulls."
            ),
            (
                "Converted '..' rainfall strings to NaN and dropped 780 missing "
                "rows (25 empty micro-territories + Bahamas 1985-1991) instead of "
                "inventing synthetic rainfall values."
            ),
            (
                "Joined all four cleaned tables on (area, year) with strict "
                "validate='many_to_one' checks -> cleaned_crop_yield.csv."
            ),
        ],
    )

    add_section_heading(doc, "3. Challenges Encountered & Solutions", level=1)
    add_body_paragraph(
        doc,
        (
            "Reconciling multi-agency agricultural datasets exposed several hidden "
            "quality traps—most notably unmapped country names and multi-station "
            "temperature row multiplication inside yield_df.csv. Resolving these "
            "issues prevents major food producers from being silently dropped."
        ),
    )
    add_dataframe_table(
        doc,
        _build_challenges_table(),
        caption="Table 2: Key Data Quality Issues and Fixes",
    )


def _add_outliers_and_scaling(
    doc: DocumentType, master_df: pd.DataFrame
) -> None:
    """Populate Section 4 covering per-crop outliers and scaling readiness."""
    add_section_heading(doc, "4. Outlier Analysis & Scaling Readiness", level=1)
    add_body_paragraph(
        doc,
        (
            "Because root and tuber crops (potatoes, cassava) naturally yield 6x "
            "to 12x more mass per hectare than cereals (wheat, sorghum), checking "
            "outliers globally flags 1,013 rows (6.4%). Evaluating 1.5*IQR bounds "
            "per crop reduces flagged rows to 476 (3.0%). Extreme values reflect "
            "real agricultural scale—such as intensive potato farming in Belgium "
            "and New Zealand (~500,000 hg/ha) or national pesticide volume in "
            "China Mainland (1,806,000 tonnes)—so valid records are retained."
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
            "To keep Week 2 exploratory charts interpretable in real physical "
            "units and prevent data leakage before train/test splitting in Week 3, "
            "data/processed/cleaned_crop_yield.csv is saved unscaled. Table 4 "
            "verifies StandardScaler and MinMaxScaler readiness; in Week 3, "
            "scalers will be fit strictly inside a Pipeline after train_test_split."
        ),
    )
    add_dataframe_table(
        doc,
        summarize_scaling_comparison(master_df),
        caption="Table 4: Feature Normalization & Scaling Verification",
    )


def _add_preliminary_eda_and_summary(
    doc: DocumentType,
    master_df: pd.DataFrame,
    crop_fig: Path,
    climate_fig: Path,
) -> None:
    """Populate Section 5 (Preliminary Findings) and Section 6 (Stats & Sample)."""
    add_section_heading(
        doc, "5. Preliminary Exploratory Analysis & Initial Findings", level=1
    )
    add_body_paragraph(
        doc,
        (
            "Initial exploratory checks on the cleaned 15,794-row dataset reveal "
            "three clear agribusiness patterns that will guide deeper Week 2 "
            "exploration and Week 3 predictive modeling:"
        ),
    )
    add_bullet_points(
        doc,
        [
            (
                "Crop-type productivity hierarchy: Root/tuber crops lead median "
                "yields (potatoes: 159,562 hg/ha; cassava: 100,000 hg/ha), whereas "
                "dryland cereals and legumes are much lower (sorghum: 12,500; "
                "soybeans: 15,911; wheat: 24,719; maize: 25,802 hg/ha)."
            ),
            (
                "Steady global yield growth (1990-2013): Global mean yield across "
                "the panel rose +33.2% (from 60,763 to 80,926 hg/ha), reflecting "
                "improved seed varieties, irrigation, and modern farm management."
            ),
            (
                "Non-linear climate signals: Cooler temperate bands (<10 C and "
                "10-20 C) average 85,231 and 78,028 hg/ha due to high-input "
                "potato and wheat zones, while arid zones (<500 mm/yr) show the "
                "lowest median yield (25,927 hg/ha). Global linear correlations "
                "with yield are modest (avg_temp r = -0.13, year r = +0.09, "
                "pesticides r = +0.06, rainfall r = +0.01), confirming that crop "
                "type and non-linear interactions matter most."
            ),
        ],
    )
    add_figure(
        doc,
        crop_fig,
        width_inches=6.0,
        caption=(
            "Figure 1: Median Crop Yield (hg/ha) Across All 10 Staple Crops "
            "(1990-2013)."
        ),
    )
    add_figure(
        doc,
        climate_fig,
        width_inches=6.2,
        caption=(
            "Figure 2: Preliminary Mean Yield Across Temperature Bands (Left) "
            "and Global Yield Growth Trend from 1990 to 2013 (Right)."
        ),
    )

    add_section_heading(doc, "6. Statistical Summary & Dataset Sample", level=1)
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
    crop_fig = _plot_crop_yield_overview(
        master_df, FIGURES_DIR / "week1_crop_yield_overview.png"
    )
    climate_fig = _plot_climate_and_trend_overview(
        master_df, FIGURES_DIR / "week1_preliminary_climate_yield.png"
    )

    doc = create_report_document(
        title=(
            "Week 1 Technical Report: Data Collection, Cleaning & "
            "Preliminary Insights"
        ),
        subtitle=(
            "Agribusiness ML Internship | Kaggle FAOSTAT, World Bank & "
            "Berkeley Earth Crop Yield Dataset"
        ),
    )
    _add_agribusiness_relevance(doc, master_df)
    _add_cleaning_and_challenges(doc, audit_df)
    _add_outliers_and_scaling(doc, master_df)
    _add_preliminary_eda_and_summary(doc, master_df, crop_fig, climate_fig)
    return save_document(doc, output_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    saved = generate_week1_report()
    logger.info("Week 1 report ready at %s", saved)
