"""Unit tests for input resolution: pattern trigger and expansion (M1, M2)."""

from __future__ import annotations

import pytest

from conftest import make_pdf
from ocr2md.expand import expand_candidates, is_pattern


# --- M1: pattern trigger -----------------------------------------------------------


@pytest.mark.parametrize("argument", ["doc*.pdf", "doc?.pdf", "doc[1].pdf", "*"])
def test_wildcard_characters_activate_pattern_mode(argument):
    assert is_pattern(argument)


@pytest.mark.parametrize(
    "argument", ["doc.pdf", "sub/doc-a.pdf", "C:\\tmp\\scan.PNG", "doc.pdf.bak"]
)
def test_plain_paths_stay_single_file(argument):
    assert not is_pattern(argument)


# --- M2: expansion -----------------------------------------------------------------


def test_expansion_filters_extension_ignores_other_files(tmp_path):
    make_pdf(tmp_path / "doc-a.pdf", [(612, 792)])
    make_pdf(tmp_path / "doc-b.pdf", [(612, 792)])
    (tmp_path / "notes.txt").write_text("ignore me")
    (tmp_path / "README").write_text("no extension")

    candidates = expand_candidates(str(tmp_path / "doc*.pdf"))

    assert [p.name for p in candidates] == ["doc-a.pdf", "doc-b.pdf"]


def test_expansion_is_non_recursive(tmp_path):
    make_pdf(tmp_path / "doc-a.pdf", [(612, 792)])
    sub = tmp_path / "sub"
    sub.mkdir()
    make_pdf(sub / "doc-b.pdf", [(612, 792)])

    candidates = expand_candidates(str(tmp_path / "*.pdf"))

    assert [p.name for p in candidates] == ["doc-a.pdf"]


def test_expansion_is_case_insensitive_on_extensions(tmp_path):
    make_pdf(tmp_path / "doc-a.PDF", [(612, 792)])
    (tmp_path / "scan.PNG").write_bytes(b"decode happens at conversion, not here")
    (tmp_path / "notes.TXT").write_text("ignored")

    candidates = expand_candidates(str(tmp_path / "*"))

    assert sorted(p.name for p in candidates) == ["doc-a.PDF", "scan.PNG"]


def test_expansion_ignores_directories(tmp_path):
    make_pdf(tmp_path / "doc-a.pdf", [(612, 792)])
    (tmp_path / "trap.pdf").mkdir()

    candidates = expand_candidates(str(tmp_path / "*.pdf"))

    assert [p.name for p in candidates] == ["doc-a.pdf"]


def test_expansion_returns_sorted_candidates(tmp_path):
    for stem in ["doc-c", "doc-a", "doc-b"]:
        make_pdf(tmp_path / f"{stem}.pdf", [(612, 792)])

    candidates = expand_candidates(str(tmp_path / "doc-*.pdf"))

    assert [p.name for p in candidates] == ["doc-a.pdf", "doc-b.pdf", "doc-c.pdf"]


def test_expansion_resolves_against_directory_part(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    make_pdf(sub / "doc-b.pdf", [(612, 792)])
    make_pdf(tmp_path / "doc-a.pdf", [(612, 792)])

    candidates = expand_candidates(str(sub / "doc*.pdf"))

    assert [p.name for p in candidates] == ["doc-b.pdf"]


def test_zero_matches_returns_empty_list(tmp_path):
    make_pdf(tmp_path / "doc-a.pdf", [(612, 792)])

    assert expand_candidates(str(tmp_path / "nomatch*.pdf")) == []


def test_all_matches_ignored_counts_as_zero(tmp_path):
    (tmp_path / "notes.txt").write_text("only text here")

    assert expand_candidates(str(tmp_path / "*")) == []


def test_missing_directory_returns_empty_list(tmp_path):
    assert expand_candidates(str(tmp_path / "missing" / "*.pdf")) == []


def test_candidates_preserve_relative_form(tmp_path, monkeypatch):
    sub = tmp_path / "sub"
    sub.mkdir()
    make_pdf(sub / "doc-b.pdf", [(612, 792)])
    monkeypatch.chdir(tmp_path)

    candidates = expand_candidates("sub/doc*.pdf")

    assert [p.as_posix() for p in candidates] == ["sub/doc-b.pdf"]


def test_bare_pattern_resolves_against_cwd(tmp_path, monkeypatch):
    make_pdf(tmp_path / "doc-a.pdf", [(612, 792)])
    make_pdf(tmp_path / "other.pdf", [(612, 792)])
    monkeypatch.chdir(tmp_path)

    candidates = expand_candidates("doc*.pdf")

    assert [p.as_posix() for p in candidates] == ["doc-a.pdf"]