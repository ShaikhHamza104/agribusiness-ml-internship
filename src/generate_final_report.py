"""Generate the Week 4 Executive Stakeholder Report (.docx) from Weeks 1-3."""

from __future__ import annotations

import logging
from pathlib import Path

from docx.document import Document as DocumentType
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd

from src.data_cleaning import ROOT_PATH
from src.eda import (
    compute_country_rankings,
    compute_crop_growth_summary,
    load_cleaned_data,
)
from src.model import run_modeling_pipeline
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
DEFAULT_REPORT_PATH: Path = ROOT_PATH / "reports" / "week4_report.docx"


def build_plain_language_findings_table() -> pd.DataFrame:
    """Translate technical Weeks 1-3 outputs into plain-language takeaways."""
    return pd.DataFrame(
        [
            {
                "Technical Result (Weeks 1-3)": (
                    "Cleaned 15,794 records across 119 countries (+20.3% gain)"
                ),
                "Plain-Language Meaning": (
                    "Fixed missing country names so major producers like China, "
                    "USA, and Vietnam are included in planning."
                ),
                "Practical Value": (
                    "Prevents blind spots in global crop supply forecasts."
                ),
            },
            {
                "Technical Result (Weeks 1-3)": (
                    "Random Forest R2 = 0.9706 | MAE = 6,674 hg/ha"
                ),
                "Plain-Language Meaning": (
                    "Our forecast model captures 97% of yield patterns and is "
                    "typically within ~0.67 tonnes per hectare."
                ),
                "Practical Value": (
                    "Supports reliable storage, transport, and budget planning."
                ),
            },
            {
                "Technical Result (Weeks 1-3)": (
                    "Pesticide within-crop rank correlation (+0.50 to +0.62)"
                ),
                "Plain-Language Meaning": (
                    "Crop protection strongly boosts harvests when matched to "
                    "the right crop, even if global averages look flat."
                ),
                "Practical Value": (
                    "Replaces blanket spraying with crop-specific input budgets."
                ),
            },
            {
                "Technical Result (Weeks 1-3)": (
                    "Heat sensitivity: Maize (-0.52), Wheat (-0.43), Cassava (+0.23)"
                ),
                "Plain-Language Meaning": (
                    "Hotter climates hurt grain harvests, while heat-tolerant "
                    "root crops like cassava continue to perform well."
                ),
                "Practical Value": (
                    "Guides climate-resilient crop switching in warm regions."
                ),
            },
            {
                "Technical Result (Weeks 1-3)": (
                    "Maize yield grew +56.6% (1990-2013); >30x country gap"
                ),
                "Plain-Language Meaning": (
                    "Modern seeds and irrigation drove major gains, yet arid "
                    "regions still harvest 10x-30x less than top producers."
                ),
                "Practical Value": (
                    "Pinpoints where irrigation and seed programs yield highest ROI."
                ),
            },
        ]
    )


def build_recommendations_table() -> pd.DataFrame:
    """Return concrete, evidence-backed stakeholder recommendations."""
    return pd.DataFrame(
        [
            {
                "Stakeholder": "Farmers & Agronomists",
                "Action to Take": (
                    "Shift heat-exposed grain acreage (>20 C) toward heat-tolerant "
                    "cassava/sweet potatoes or drought-hardy sorghum."
                ),
                "Expected Impact": (
                    "Protects farm income and stabilizes harvests during warm "
                    "or dry seasons."
                ),
                "Key Assumption / Limit": (
                    "Requires local soil suitability and buyer market access."
                ),
            },
            {
                "Stakeholder": "Input & Crop-Protection Suppliers",
                "Action to Take": (
                    "Bundle crop-specific pesticide guidance for sorghum, rice, "
                    "and maize instead of uniform national quotas."
                ),
                "Expected Impact": (
                    "Improves input return on investment and cuts chemical waste."
                ),
                "Key Assumption / Limit": (
                    "Dataset tracks national tonnes, not per-hectare dosages."
                ),
            },
            {
                "Stakeholder": "Supply-Chain & Coop Managers",
                "Action to Take": (
                    "Adopt the yield forecast model (~0.67 tonnes/ha avg error) "
                    "for pre-season warehouse, transport, and pricing plans."
                ),
                "Expected Impact": (
                    "Reduces post-harvest spoilage and emergency import costs."
                ),
                "Key Assumption / Limit": (
                    "Model must be retrained periodically on post-2013 weather."
                ),
            },
            {
                "Stakeholder": "Agricultural Policymakers",
                "Action to Take": (
                    "Prioritize small-scale irrigation and improved seed access "
                    "in low-yield arid regions (<500 mm/year rainfall)."
                ),
                "Expected Impact": (
                    "Narrows the 10x-30x regional yield gap and boosts food "
                    "security."
                ),
                "Key Assumption / Limit": (
                    "Requires complementary rural credit and extension support."
                ),
            },
        ]
    )


def plot_executive_climate_and_crop_summary(
    df: pd.DataFrame, output_path: Path
) -> Path:
    """Save a 2-panel executive chart of yield by rainfall zone and crop growth."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    work = df.copy()
    work["rain_zone"] = pd.cut(
        work["average_rain_fall_mm_per_year"],
        bins=[0.0, 500.0, 1000.0, 2000.0, 5000.0],
        labels=["Arid (<500mm)", "Moderate", "Humid", "Tropical (>2000mm)"],
    )
    rain_medians = (
        work.groupby("rain_zone", observed=True)["hg/ha_yield"].median()
    )
    growth_df = compute_crop_growth_summary(work).sort_values(
        "pct_growth", ascending=True
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    try:
        axes[0].bar(
            rain_medians.index.astype(str),
            rain_medians.to_numpy(dtype=float),
            color="#2D6A4F",
        )
        axes[0].set_title(
            "Median Yield by Rainfall Zone", fontsize=11, fontweight="bold"
        )
        axes[0].set_ylabel("Median Yield (hg/ha)")
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        axes[1].barh(
            growth_df["crop"],
            growth_df["pct_growth"].to_numpy(dtype=float),
            color="#40916C",
        )
        axes[1].set_title(
            "Crop Yield Growth (1990-94 vs. 2009-13)",
            fontsize=11,
            fontweight="bold",
        )
        axes[1].set_xlabel("Yield Growth (%)")
        axes[1].grid(axis="x", linestyle="--", alpha=0.35)

        fig.suptitle(
            "Executive Snapshot: Water Availability & Long-Term Crop Gains",
            fontsize=12.5,
            fontweight="bold",
            y=1.03,
        )
        fig.tight_layout()
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
    finally:
        plt.close(fig)

    logger.info("Saved executive summary chart to %s", output_path)
    return output_path


def _add_executive_summary_and_synthesis(
    doc: DocumentType, df: pd.DataFrame, exec_chart: Path
) -> None:
    """Populate Executive Summary and Plain-Language Synthesis sections."""
    add_section_heading(doc, "1. Executive Summary", level=1)
    add_body_paragraph(
        doc,
        (
            "Across four weeks of analysis covering 15,794 agricultural records "
            "from 119 countries (1990-2013), we built a reliable crop yield "
            "forecasting system that explains 97% of harvest variation with an "
            "average error of ~0.67 tonnes per hectare. Our findings show that "
            "matching the right crop to local temperature and rainfall—paired "
            "with targeted crop protection—matters far more than simply buying "
            "more chemical inputs."
        ),
    )
    add_bullet_points(
        doc,
        [
            (
                f"Complete global view: {len(df):,} clean records across "
                f"{df['area'].nunique()} countries and {df['item'].nunique()} "
                "staple food crops."
            ),
            (
                "High forecast accuracy: Our yield model predicts harvests "
                "within ~0.67 tonnes per hectare on unseen test data."
            ),
            (
                "Biggest opportunity: Closing water and seed gaps in dry "
                "regions (<500 mm rainfall/year) and aligning crops to climate "
                "zones."
            ),
        ],
    )

    add_section_heading(
        doc, "2. Plain-Language Synthesis of Key Findings", level=1
    )
    add_body_paragraph(
        doc,
        (
            "To make technical results immediately useful for non-technical "
            "decision-makers, Table 1 translates our data cleaning, exploratory "
            "charts, and machine learning results into everyday business terms."
        ),
    )
    add_dataframe_table(
        doc,
        build_plain_language_findings_table(),
        caption="Table 1: Plain-Language Translation of Analytical & Model Findings",
    )
    add_figure(
        doc,
        exec_chart,
        width_inches=6.2,
        caption=(
            "Figure 1: Water Availability Drives Median Yield (Left), While "
            "Maize and Root Crops Led Long-Term Productivity Gains (Right)."
        ),
    )


def _add_implications_and_recommendations(
    doc: DocumentType,
    df: pd.DataFrame,
    importance_chart: Path,
) -> None:
    """Populate Sector Implications, Recommendations, and Conclusion."""
    top_countries, bottom_countries = compute_country_rankings(df)
    top_name = str(top_countries.loc[0, "area"]).title()
    bottom_name = str(bottom_countries.loc[0, "area"]).title()

    add_section_heading(
        doc, "3. Implications for the Agribusiness Sector", level=1
    )
    add_body_paragraph(
        doc,
        (
            "These results carry three direct operational implications across "
            "the agricultural value chain—from farm planning to national trade:"
        ),
    )
    add_bullet_points(
        doc,
        [
            (
                "Climate risk & crop planning: Rising temperatures hurt staple "
                "grains (maize and wheat), whereas tropical root crops (cassava) "
                "remain resilient. Long-term procurement contracts should factor "
                "in regional warming trends."
            ),
            (
                "Input cost efficiency: Crop protection (pesticides) shows strong "
                "harvest benefits only when tailored to specific crops like "
                "sorghum, rice, and maize—avoiding wasteful blanket application."
            ),
            (
                f"Regional yield stability: A >30x gap separates top intensive "
                f"producers ({top_name}) from dryland regions ({bottom_name}). "
                "Targeted irrigation and modern seed access offer far higher "
                "returns than expanding farmland alone."
            ),
        ],
    )
    if importance_chart.is_file():
        add_figure(
            doc,
            importance_chart,
            width_inches=5.8,
            caption=(
                "Figure 2: Key Drivers of Crop Yield Identified by the Model "
                "(Crop Type, Pesticide Use, Rainfall, and Temperature)."
            ),
        )

    add_section_heading(
        doc, "4. Actionable Stakeholder Recommendations", level=1
    )
    add_body_paragraph(
        doc,
        (
            "Table 2 outlines practical next steps grounded in our model and "
            "historical trends, specifying who should act, expected impact, and "
            "key assumptions."
        ),
    )
    add_dataframe_table(
        doc,
        build_recommendations_table(),
        caption="Table 2: Evidence-Backed Action Plan for Agribusiness Stakeholders",
    )

    add_section_heading(doc, "5. Conclusion & Next Steps", level=1)
    add_body_paragraph(
        doc,
        (
            "By combining clean multi-agency data, crop-level climate insights, "
            "and a reliable yield prediction model, agribusiness leaders can "
            "move from reactive crisis management to proactive, data-driven "
            "planning. As a next step, integrating farm-level soil health, "
            "fertilizer rates, and post-2013 weather updates will sharpen local "
            "forecasts even further."
        ),
    )


def generate_week4_report(output_path: Path = DEFAULT_REPORT_PATH) -> Path:
    """Build and save the Week 4 executive stakeholder Word report."""
    df = load_cleaned_data()
    exec_chart = plot_executive_climate_and_crop_summary(
        df, FIGURES_DIR / "week4_stakeholder_summary.png"
    )
    importance_chart = FIGURES_DIR / "week3_feature_importances.png"
    if not importance_chart.is_file():
        artifacts = run_modeling_pipeline(n_estimators=150, random_state=42)
        importance_chart = artifacts.figure_paths["feature_importances"]

    doc = create_report_document(
        title="Week 4 Final Report: Agribusiness Findings & Recommendations",
        subtitle=(
            "Executive Summary for Agribusiness Stakeholders | "
            "Global Crop Yield & Climate Analysis (1990-2013)"
        ),
    )
    _add_executive_summary_and_synthesis(doc, df, exec_chart)
    _add_implications_and_recommendations(doc, df, importance_chart)
    return save_document(doc, output_path)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    saved = generate_week4_report()
    logger.info("Week 4 final report ready at %s", saved)
