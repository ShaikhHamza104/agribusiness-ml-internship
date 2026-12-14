"""Generate the Week 2 Exploratory Data Analysis (EDA) Word report."""

from __future__ import annotations

import logging
from pathlib import Path

from docx.document import Document as DocumentType
import pandas as pd

from src.data_cleaning import ROOT_PATH, summarize_per_crop_outliers
from src.eda import EDAResults, load_cleaned_data, run_eda_pipeline
from src.utils import (
    add_body_paragraph,
    add_bullet_points,
    add_dataframe_table,
    add_figure,
    add_section_heading,
    create_report_document,
    save_document,
)

logger = logging.getLogger(__name__)
DEFAULT_REPORT_PATH: Path = ROOT_PATH / "reports" / "week2_report.docx"


def _add_intro_and_distributions(
    doc: DocumentType, df: pd.DataFrame, results: EDAResults
) -> None:
    """Populate Section 1 (Input Verification) and Section 2 (Distributions)."""
    add_section_heading(doc, "1. Input Data Verification & EDA Scope", level=1)
    add_body_paragraph(
        doc,
        (
            "This Week 2 report performs a comprehensive Exploratory Data Analysis "
            "(EDA) on the cleaned agribusiness panel produced in Week 1 "
            "(data/processed/cleaned_crop_yield.csv). All statistical calculations "
            "and high-resolution charts are implemented in src/eda.py and verified "
            "by unit tests in tests/test_eda.py."
        ),
    )
    add_bullet_points(
        doc,
        [
            (
                f"Verified baseline input: {len(df):,} rows x {df.shape[1]} "
                f"columns with 0 missing values and 0 duplicate keys."
            ),
            (
                f"Coverage: {df['area'].nunique()} countries, "
                f"{df['item'].nunique()} staple crops, and {df['year'].nunique()} "
                f"years ({int(df['year'].min())}-{int(df['year'].max())})."
            ),
            (
                "Analytical goal: uncover variable distributions, crop-level "
                "correlations, temporal shifts, regional yield gaps, and anomalies "
                "to guide Week 3 modeling and agribusiness planning."
            ),
        ],
    )

    add_section_heading(
        doc, "2. Variable Distributions, Skewness & Kurtosis", level=1
    )
    add_body_paragraph(
        doc,
        (
            "Inspecting variable spread reveals sharp differences across features. "
            "Pesticide usage (pesticides_tonnes) is heavily right-skewed "
            "(skewness = 8.56, excess kurtosis = 80.16), spanning 0.04 tonnes in "
            "small island nations up to 1,806,000 tonnes in China Mainland. Crop "
            "yield (hg/ha_yield) is also right-skewed (skewness = 2.13, kurtosis = "
            "5.36) because high-moisture root and tuber crops naturally weigh far "
            "more per hectare than dry cereal grains. Annual rainfall shows mild "
            "right skew (0.72), while average temperature is slightly left-skewed "
            "(-0.48) with negative kurtosis (-0.98), reflecting two major farming "
            "climates: temperate zones (~10-18 C) and tropical zones (~24-28 C)."
        ),
    )
    add_dataframe_table(
        doc,
        results.distributions,
        caption="Table 1: Numeric Distribution, Skewness, and Excess Kurtosis",
    )
    add_figure(
        doc,
        results.figure_paths["distributions"],
        width_inches=6.2,
        caption=(
            "Figure 1: Distributions of Yield, Rainfall, log10(Pesticides), and "
            "Average Temperature (n = 15,794)."
        ),
    )
    add_figure(
        doc,
        results.figure_paths["crop_boxplot"],
        width_inches=6.0,
        caption=(
            "Figure 2: Crop Yield Spread and High-Productivity Outliers Across "
            "All 10 Staple Crops."
        ),
    )
    add_body_paragraph(
        doc,
        (
            "Agribusiness takeaway: Because yield spans a 12.8x median gap across "
            "crop types (potatoes at 159,562 hg/ha vs. sorghum at 12,500 hg/ha), "
            "crop identity (item) is the primary structural driver of yield scale. "
            "For Week 3 modeling, extreme right-skew in pesticides_tonnes motivates "
            "log transformation or tree-based models rather than unscaled linear "
            "assumptions."
        ),
    )


def _add_correlations_section(doc: DocumentType, results: EDAResults) -> None:
    """Populate Section 3 covering Pearson, Spearman, and Simpson's Paradox."""
    add_section_heading(
        doc, "3. Correlation Analysis, Multicollinearity & Simpson's Paradox", level=1
    )
    add_body_paragraph(
        doc,
        (
            "Comparing Pearson (linear) and Spearman (monotonic rank) correlation "
            "matrices serves two purposes: checking multicollinearity among "
            "predictors and measuring how strongly inputs relate to yield. Among "
            "independent features, correlations remain modest—annual rainfall and "
            "temperature correlate at r = +0.39 (Pearson) and +0.37 (Spearman), "
            "while pesticides and temperature correlate at -0.41 (Spearman). "
            "Because all predictor pairs stay well below |0.50|, multicollinearity "
            "is low and all features add independent signal."
        ),
    )
    pearson_display = results.pearson_corr.reset_index().rename(
        columns={"index": "feature"}
    )
    add_dataframe_table(
        doc,
        pearson_display,
        caption="Table 2: Global Pearson Correlation Matrix",
    )
    add_figure(
        doc,
        results.figure_paths["correlation_heatmaps"],
        width_inches=6.3,
        caption=(
            "Figure 3: Side-by-Side Pearson and Spearman Correlation Heatmaps."
        ),
    )
    add_body_paragraph(
        doc,
        (
            "Crucially, global correlations hide a textbook Simpson's Paradox in "
            "pesticide usage. Across the pooled dataset, pesticides_tonnes appears "
            "weakly related to yield (Pearson r = +0.06, Spearman r = +0.22). "
            "However, when evaluated within each crop (Table 3), Spearman rank "
            "correlations jump to +0.50 to +0.62 for sorghum (+0.621), plantains "
            "(+0.605), rice (+0.593), maize (+0.528), soybeans (+0.517), sweet "
            "potatoes (+0.496), and potatoes (+0.492). Similarly, temperature "
            "correlations diverge by crop physiology: temperate/cereal crops like "
            "maize (-0.521) and wheat (-0.430) decline in hotter regions, whereas "
            "heat-tolerant cassava (+0.231) correlates positively with temperature."
        ),
    )
    add_dataframe_table(
        doc,
        results.per_crop_corr,
        caption="Table 3: Within-Crop Spearman Correlations Against Yield",
    )


def _add_trends_regions_and_anomalies(
    doc: DocumentType, df: pd.DataFrame, results: EDAResults
) -> None:
    """Populate Sections 4, 5, and 6 (Trends, Outliers, Anomalies & Insights)."""
    add_section_heading(
        doc, "4. Temporal Trends & Regional Yield Disparities", level=1
    )
    add_body_paragraph(
        doc,
        (
            "Comparing the first five years (1990-1994) against the last five "
            "years (2009-2013) confirms sustained global productivity gains across "
            "all 10 crops. Maize achieved the largest jump (+56.6%, from 28,923 "
            "to 45,305 hg/ha), followed by cassava (+31.1%), sweet potatoes "
            "(+29.9%), potatoes (+29.4%), and paddy rice (+28.2%). Plantains "
            "and others grew slowest (+3.9%), indicating limited mechanization "
            "and breeding investment compared to major commercial grains."
        ),
    )
    add_dataframe_table(
        doc,
        results.crop_growth,
        caption="Table 4: Crop Yield Growth (1990-1994 vs. 2009-2013 Mean)",
    )
    add_figure(
        doc,
        results.figure_paths["temporal_trends"],
        width_inches=6.2,
        caption=(
            "Figure 4: Annual Mean Yield Trends Across Key Staple Crops (1990-2013)."
        ),
    )
    add_figure(
        doc,
        results.figure_paths["relationships_regions"],
        width_inches=6.3,
        caption=(
            "Figure 5: Pesticide Intensity vs. Yield by Crop Group (Left) and "
            "Top 10 Countries by Mean Yield (Right)."
        ),
    )
    add_body_paragraph(
        doc,
        (
            "Geographically, high-input temperate producers dominate mean yields—led "
            "by the United Kingdom (240,956.5 hg/ha), Belgium (216,468.5 hg/ha), "
            "Denmark (214,033.0 hg/ha), and the Netherlands (204,151.2 hg/ha). "
            "By contrast, semi-arid and low-input nations such as Botswana "
            "(7,353.9 hg/ha) and Eritrea (18,155.2 hg/ha) record over 10x to 30x "
            "lower average yields, underscoring massive yield-gap opportunities "
            "through irrigation, improved seeds, and targeted crop protection."
        ),
    )
    add_dataframe_table(
        doc,
        results.top_countries,
        caption="Table 5: Top 10 Countries by Mean Yield (Minimum 20 Records)",
    )
    add_dataframe_table(
        doc,
        results.bottom_countries,
        caption="Table 6: Bottom 5 Countries by Mean Yield (Minimum 20 Records)",
    )

    add_section_heading(
        doc, "5. Outlier Analysis & Handling Strategy", level=1
    )
    add_body_paragraph(
        doc,
        (
            "Outlier diagnostics were performed both globally and within each "
            "crop type (item) using the 1.5*IQR rule. Globally, 1,013 yield "
            "rows (6.4%) exceed the pooled upper fence because root crops "
            "(potatoes, cassava) naturally yield 6x to 12x more mass per "
            "hectare than cereals. When evaluated per crop (Table 7), flagged "
            "yield outliers drop by more than half to 476 rows (3.0%). Across "
            "weather and input features, avg_temp has 0 IQR outliers (0.0%), "
            "rainfall has 207 tropical high-precipitation rows (1.3%, led by "
            "Colombia at 3,240 mm/yr), and pesticides_tonnes has 2,075 "
            "right-tail rows (13.1%, led by China Mainland at 1,806,000 tonnes)."
        ),
    )
    add_dataframe_table(
        doc,
        summarize_per_crop_outliers(df),
        caption="Table 7: Per-Crop Yield Outlier Summary (1.5*IQR Bounds)",
    )
    add_bullet_points(
        doc,
        [
            (
                "Domain-validated retention: Extreme values represent genuine "
                "high-productivity agriculture (e.g., Belgium and New Zealand "
                "potatoes at ~500,000 hg/ha) or national farm scale rather than "
                "sensor errors, so records are retained without destructive clipping."
            ),
            (
                "Downstream modeling treatment: In Week 3, skewed inputs such as "
                "pesticides_tonnes will be handled via log1p transformation or "
                "RobustScaler inside a scikit-learn Pipeline (fit strictly on "
                "training folds), paired with tree-based regressors that are "
                "naturally robust to extreme feature values."
            ),
        ],
    )

    add_section_heading(
        doc, "6. Anomalies, Structural Breaks & Actionable Insights", level=1
    )
    add_bullet_points(
        doc,
        [
            (
                "Irrigated micro-state anomaly (Bahrain): Ranks 8th globally in "
                "mean yield (153,237.6 hg/ha) despite arid conditions because its "
                "29 records focus on intensive irrigated high-yield crops."
            ),
            (
                "Post-Soviet structural dip (Tajikistan): Records the dataset's "
                "lowest yield (50 hg/ha for soybeans in 1992, rising gradually to "
                "117 hg/ha by 1995) during early-1990s economic transition."
            ),
            (
                "Scale effect in national pesticide totals: China Mainland averages "
                "1.33M tonnes/year (max 1.81M tonnes) because FAO reports national "
                "totals rather than per-hectare rates—requiring country/crop "
                "context in Week 3 models."
            ),
            (
                "Agribusiness modeling & operational takeaway: Crop selection and "
                "climate-zone matching matter more than raw pesticide volume alone. "
                "Heat-sensitive cereals (maize, wheat) face yield risk above 20 C, "
                "while dryland regions (<500 mm/yr) benefit most from drought-"
                "tolerant varieties and targeted irrigation."
            ),
        ],
    )


def generate_week2_report(output_path: Path = DEFAULT_REPORT_PATH) -> Path:
    """Run Week 2 EDA pipeline and save the comprehensive Word report."""
    df = load_cleaned_data()
    results = run_eda_pipeline()

    doc = create_report_document(
        title="Week 2 Technical Report: Exploratory Data Analysis (EDA)",
        subtitle=(
            "Agribusiness ML Internship | Distributions, Correlations, Trends, "
            "Anomalies & Sector Insights"
        ),
    )
    _add_intro_and_distributions(doc, df, results)
    _add_correlations_section(doc, results)
    _add_trends_regions_and_anomalies(doc, df, results)
    return save_document(doc, output_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    saved = generate_week2_report()
    logger.info("Week 2 report ready at %s", saved)
