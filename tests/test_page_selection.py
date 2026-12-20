"""Unit tests for page-selection parsing and bounds validation."""

from __future__ import annotations

import pytest

from ocr2md.page_selection import PageSelectionError, parse_page_selection


def test_single_page():
    assert parse_page_selection("3").resolve(10) == (3,)


def test_range():
    assert parse_page_selection("2-4").resolve(10) == (2, 3, 4)


def test_mixed_list():
    assert parse_page_selection("1,2,3,7-10,15").resolve(20) == (
        1, 2, 3, 7, 8, 9, 10, 15,
    )


def test_unsorted_input_normalizes_to_document_order():
    assert parse_page_selection("15,1,7-10,3").resolve(20) == (
        1, 3, 7, 8, 9, 10, 15,
    )


def test_duplicates_and_overlapping_ranges_deduplicated():
    assert parse_page_selection("2,2,1-3,2-4").resolve(10) == (1, 2, 3, 4)


def test_adjacent_ranges_merge():
    assert parse_page_selection("1-2,3-4").resolve(10) == (1, 2, 3, 4)


def test_whitespace_tolerated():
    assert parse_page_selection(" 1 , 2 - 4 , 7 ").resolve(10) == (1, 2, 3, 4, 7)


def test_leading_zeros_and_single_page_range():
    assert parse_page_selection("01,1-1").resolve(10) == (1,)


def test_bounds_accept_exact_page_count():
    assert parse_page_selection("1-3").resolve(3) == (1, 2, 3)


def test_bounds_reject_page_beyond_count():
    with pytest.raises(PageSelectionError) as exc_info:
        parse_page_selection("1,4").resolve(3)
    assert "page 4" in str(exc_info.value)


def test_bounds_reject_range_endpoint_beyond_count():
    with pytest.raises(PageSelectionError) as exc_info:
        parse_page_selection("2-99").resolve(3)
    assert "page 4" in str(exc_info.value)


def test_huge_page_number_is_bounds_error_not_crash():
    with pytest.raises(PageSelectionError):
        parse_page_selection("9" * 30).resolve(3)


@pytest.mark.parametrize(
    "spec",
    [
        "",
        "   ",
        "1,,2",
        ",1",
        "1,",
        "a",
        "1-a",
        "1.5",
        "0",
        "0-2",
        "-1",
        "10-7",
        "7-",
        "-10",
        "1-2-3",
        "1 - - 2",
    ],
)
def test_invalid_syntax_rejected(spec):
    with pytest.raises(PageSelectionError):
        parse_page_selection(spec)


def test_canonical_form_compresses_runs():
    assert parse_page_selection("15,1,7-10,3,2").to_spec() == "1-3,7-10,15"


def test_canonical_form_single_pages():
    assert parse_page_selection("5,1").to_spec() == "1,5"
