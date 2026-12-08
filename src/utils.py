"""Shared python-docx report building utilities for weekly deliverables."""

from __future__ import annotations

from collections.abc import Sequence
import logging
from pathlib import Path

from docx import Document
from docx.document import Document as DocumentType
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches, Pt, RGBColor
from docx.table import _Cell
import pandas as pd

logger = logging.getLogger(__name__)

HEADER_BG_HEX = "1B4332"
ALT_ROW_BG_HEX = "F4F7F5"
CODE_BG_HEX = "F2F4F7"
TITLE_COLOR = RGBColor(27, 67, 50)
MUTED_COLOR = RGBColor(90, 100, 110)


def _shade_cell(cell: _Cell, hex_color: str) -> None:
    """Apply background shading to a Word table cell."""
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _format_cell_text(
    cell: _Cell,
    text: str,
    *,
    bold: bool = False,
    font_size: float = 9.0,
    color: RGBColor | None = None,
) -> None:
    """Set formatted text on a table cell's primary paragraph."""
    paragraph = cell.paragraphs[0]
    paragraph.paragraph_format.space_before = Pt(2)
    paragraph.paragraph_format.space_after = Pt(2)
    run = paragraph.add_run(text)
    run.bold = bold
    run.font.name = "Calibri"
    run.font.size = Pt(font_size)
    if color is not None:
        run.font.color.rgb = color


def create_report_document(title: str, subtitle: str) -> DocumentType:
    """Initialize a styled Word document with standard margins and title header.

    Args:
        title: Main report title.
        subtitle: Short subtitle or metadata line shown under the title.

    Returns:
        Configured python-docx Document instance.
    """
    doc = Document()
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(0.8)
        section.right_margin = Inches(0.8)

    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    title_p = doc.add_paragraph()
    title_p.paragraph_format.space_after = Pt(4)
    title_run = title_p.add_run(title)
    title_run.bold = True
    title_run.font.size = Pt(20)
    title_run.font.color.rgb = TITLE_COLOR

    sub_p = doc.add_paragraph()
    sub_p.paragraph_format.space_after = Pt(12)
    sub_run = sub_p.add_run(subtitle)
    sub_run.font.size = Pt(10.5)
    sub_run.font.color.rgb = MUTED_COLOR

    return doc


def add_section_heading(
    doc: DocumentType, text: str, *, level: int = 1
) -> None:
    """Add a styled section heading to the document.

    Args:
        doc: Target Word document.
        text: Heading text.
        level: Heading level (1-3).
    """
    heading = doc.add_heading(text, level=level)
    for run in heading.runs:
        run.font.name = "Calibri"
        run.font.color.rgb = TITLE_COLOR


def add_body_paragraph(doc: DocumentType, text: str) -> None:
    """Add a body paragraph with clean spacing.

    Args:
        doc: Target Word document.
        text: Paragraph content.
    """
    p = doc.add_paragraph(text)
    p.paragraph_format.space_after = Pt(6)


def add_bullet_points(doc: DocumentType, items: Sequence[str]) -> None:
    """Add bulleted list items to the document.

    Args:
        doc: Target Word document.
        items: Sequence of bullet strings.
    """
    for item in items:
        p = doc.add_paragraph(item, style="List Bullet")
        p.paragraph_format.space_after = Pt(3)


def add_dataframe_table(
    doc: DocumentType,
    df: pd.DataFrame,
    *,
    max_rows: int = 25,
    caption: str | None = None,
) -> None:
    """Render a DataFrame as a styled Word table.

    Args:
        doc: Target Word document.
        df: DataFrame to embed.
        max_rows: Maximum number of data rows to display.
        caption: Optional table title placed above the table.

    Raises:
        ValueError: If ``df`` is empty or ``max_rows <= 0``.
    """
    if df.empty:
        raise ValueError("Cannot render an empty DataFrame table.")
    if max_rows <= 0:
        raise ValueError("max_rows must be greater than 0.")

    if caption is not None:
        cap_p = doc.add_paragraph()
        cap_p.paragraph_format.space_before = Pt(6)
        cap_p.paragraph_format.space_after = Pt(3)
        cap_run = cap_p.add_run(caption)
        cap_run.bold = True
        cap_run.font.size = Pt(10)

    display_df = df.head(max_rows).copy()
    table = doc.add_table(rows=1, cols=len(display_df.columns))
    table.style = "Table Grid"

    header_cells = table.rows[0].cells
    for col_idx, col_name in enumerate(display_df.columns):
        _shade_cell(header_cells[col_idx], HEADER_BG_HEX)
        _format_cell_text(
            header_cells[col_idx],
            str(col_name),
            bold=True,
            font_size=9,
            color=RGBColor(255, 255, 255),
        )

    for row_idx, row_values in enumerate(
        display_df.itertuples(index=False, name=None)
    ):
        row_cells = table.add_row().cells
        for col_idx, value in enumerate(row_values):
            if row_idx % 2 == 1:
                _shade_cell(row_cells[col_idx], ALT_ROW_BG_HEX)
            _format_cell_text(row_cells[col_idx], str(value), font_size=8.5)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_code_block(
    doc: DocumentType, code: str, *, caption: str | None = None
) -> None:
    """Add a shaded monospace code block to the document.

    Args:
        doc: Target Word document.
        code: Source code snippet to render.
        caption: Optional caption placed above the code block.
    """
    if caption is not None:
        cap_p = doc.add_paragraph()
        cap_p.paragraph_format.space_after = Pt(2)
        cap_run = cap_p.add_run(caption)
        cap_run.bold = True
        cap_run.font.size = Pt(9.5)

    table = doc.add_table(rows=1, cols=1)
    table.style = "Table Grid"
    cell = table.rows[0].cells[0]
    _shade_cell(cell, CODE_BG_HEX)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    run = p.add_run(code.strip())
    run.font.name = "Consolas"
    run.font.size = Pt(8.5)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(4)


def add_figure(
    doc: DocumentType,
    image_path: Path,
    *,
    width_inches: float = 6.2,
    caption: str | None = None,
) -> None:
    """Embed a saved high-resolution figure into the document.

    Args:
        doc: Target Word document.
        image_path: Path to the saved image file.
        width_inches: Target image width in inches.
        caption: Optional figure caption placed below the image.

    Raises:
        FileNotFoundError: If ``image_path`` does not exist.
    """
    if not image_path.is_file():
        raise FileNotFoundError(f"Figure not found: {image_path}")

    doc.add_picture(str(image_path), width=Inches(width_inches))
    if caption is not None:
        cap_p = doc.add_paragraph()
        cap_p.paragraph_format.space_after = Pt(8)
        cap_run = cap_p.add_run(caption)
        cap_run.italic = True
        cap_run.font.size = Pt(9)
        cap_run.font.color.rgb = MUTED_COLOR


def save_document(doc: DocumentType, output_path: Path) -> Path:
    """Save a python-docx Document safely to disk.

    Args:
        doc: Populated Word document.
        output_path: Destination ``.docx`` file path.

    Returns:
        Resolved path to the saved ``.docx`` file.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(output_path))
    logger.info("Saved Word report to %s", output_path)
    return output_path
