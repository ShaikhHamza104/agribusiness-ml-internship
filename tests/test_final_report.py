"""Unit tests for Week 4 executive report helpers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.generate_final_report import (
    build_plain_language_findings_table,
    build_recommendations_table,
    plot_executive_climate_and_crop_summary,
)


def test_build_plain_language_findings_table_has_expected_columns() -> None:
    """Plain-language synthesis table should contain 5 core findings."""
    df = build_plain_language_findings_table()

    assert len(df) == 5
    assert list(df.columns) == [
        "Technical Result (Weeks 1-3)",
        "Plain-Language Meaning",
        "Practical Value",
    ]


def test_build_recommendations_table_covers_stakeholders() -> None:
    """Recommendations table should define stakeholder, action, impact, limit."""
    df = build_recommendations_table()

    assert len(df) == 4
    assert "Stakeholder" in df.columns
    assert "Expected Impact" in df.columns


def test_plot_executive_climate_and_crop_summary_creates_png(
    tmp_path: Path,
) -> None:
    """Executive summary chart function should save a non-empty PNG file."""
    df = pd.DataFrame(
        {
            "area": ["india", "india", "brazil", "brazil"],
            "item": ["wheat", "wheat", "maize", "maize"],
            "year": [1991, 2012, 1992, 2013],
            "average_rain_fall_mm_per_year": [400.0, 900.0, 1500.0, 2200.0],
            "hg/ha_yield": [20000.0, 30000.0, 35000.0, 50000.0],
        }
    )
    out = tmp_path / "exec_summary.png"

    result = plot_executive_climate_and_crop_summary(df, out)

    assert result == out
    assert out.is_file()
    assert out.stat().st_size > 0
