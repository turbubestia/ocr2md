"""Live-model test for chart table removal (gated).

Skipped unless ``LIVE_TABLE_BBOX_TEST`` is set to the OCR server's base URL
(e.g. ``http://192.168.1.147:8080/v1``). Unlike the rest of the suite, this
test talks to the real LightOnOCR server: it renders a dummy x/y plot,
asserts the raw grounding response carries a ``chart`` placeholder with an
HTML table, and then asserts ``FigureExtractor`` drops the table.
"""

from __future__ import annotations

import io
import os
import re

import pytest
from PIL import Image, ImageDraw

from ocr2md.grounding import FigureExtractor
from ocr2md.ocr_client import OCRClient
from ocr2md.settings import DEFAULT_MODEL_ID

pytestmark = pytest.mark.skipif(
    not os.environ.get("LIVE_TABLE_BBOX_TEST"),
    reason="set LIVE_TABLE_BBOX_TEST to the OCR server base URL to run",
)


def make_xy_plot() -> bytes:
    """Render a simple x/y plot: axes, ticks, points, and axis labels."""
    image = Image.new("RGB", (800, 600), "white")
    draw = ImageDraw.Draw(image)
    left, top, right, bottom = 100, 60, 720, 480
    draw.line([(left, bottom), (right, bottom)], fill="black", width=2)
    draw.line([(left, top), (left, bottom)], fill="black", width=2)
    for i in range(6):
        x = left + i * (right - left) // 5
        draw.line([(x, bottom), (x, bottom - 8)], fill="black", width=2)
        draw.text((x - 4, bottom + 10), str(i), fill="black")
    for i in range(5):
        y = bottom - i * (bottom - top) // 4
        draw.line([(left - 8, y), (left, y)], fill="black", width=2)
        draw.text((left - 30, y - 6), str(i), fill="black")
    for i in range(6):
        x = left + i * (right - left) // 5
        y = bottom - (i * i * (bottom - top)) // 100
        draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill="red")
    draw.text((left + 200, bottom + 30), "x", fill="black")
    draw.text((30, top + 100), "y", fill="black")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def test_live_chart_table_is_dropped(tmp_path):
    base_url = os.environ["LIVE_TABLE_BBOX_TEST"]
    raster = make_xy_plot()

    result = OCRClient(base_url, DEFAULT_MODEL_ID).ocr_image(
        page="live-chart", image_png=raster, grounding=True
    )
    assert result.text.strip(), "live OCR returned an empty response"
    assert re.search(r"!\[chart\]\([^)]*\)", result.text), (
        f"no chart placeholder in live response:\n{result.text}"
    )
    assert re.search(r"<table\b", result.text, re.IGNORECASE), (
        f"no <table> in live response:\n{result.text}"
    )
    assert re.search(r"</table\s*>", result.text, re.IGNORECASE), (
        f"no </table> in live response:\n{result.text}"
    )

    processed = FigureExtractor(tmp_path / "chart.png").process_page(
        result.text, raster
    )

    assert processed.warnings == ()
    assert "![](chart/figure-1.png)" in processed.text
    assert not re.search(r"<table\b", processed.text, re.IGNORECASE)
    assert not re.search(r"</table\s*>", processed.text, re.IGNORECASE)
    assert (tmp_path / "chart" / "figure-1.png").exists()
