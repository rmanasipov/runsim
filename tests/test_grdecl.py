"""Tests for the GRDECL text utilities."""

import numpy as np
import pytest

from runsim.io.grdecl import (
    format_array,
    include_files,
    keyword_span,
    read_deck_keyword,
    read_keyword,
    slice_keywords,
)

GRID = """\
-- a comment
SPECGRID
  3 2 1 1 F /

ACTNUM
  4*1 2*0 /

PORO
  6*0.2 /
"""


@pytest.fixture
def grid_file(tmp_path):
    path = tmp_path / "GRID.grdecl"
    path.write_text(GRID)
    return path


class TestReadKeyword:
    def test_reads_values(self, grid_file):
        np.testing.assert_array_equal(read_keyword(grid_file, "SPECGRID")[:3], [3, 2, 1])

    def test_expands_repeat_counts(self, grid_file):
        np.testing.assert_array_equal(read_keyword(grid_file, "ACTNUM"), [1, 1, 1, 1, 0, 0])

    def test_missing_keyword_returns_none(self, grid_file):
        assert read_keyword(grid_file, "PERMX") is None

    def test_does_not_match_a_keyword_inside_a_line(self, tmp_path):
        path = tmp_path / "x.grdecl"
        path.write_text("-- PORO is not declared here\nACTNUM\n 1 /\n")
        assert read_keyword(path, "PORO") is None


class TestKeywordSpan:
    def test_span_covers_terminating_slash(self, grid_file):
        text = grid_file.read_text()
        start, end = keyword_span(text, "ACTNUM")
        assert text[start:end].startswith("ACTNUM")
        assert text[start:end].endswith("/")

    def test_missing_returns_none(self, grid_file):
        assert keyword_span(grid_file.read_text(), "PERMX") is None


class TestSliceKeywords:
    def test_copies_requested_keywords_in_file_order(self, grid_file):
        sliced = slice_keywords(grid_file, ["ACTNUM", "SPECGRID"])
        assert sliced.index("SPECGRID") < sliced.index("ACTNUM")
        assert "PORO" not in sliced

    def test_skips_absent_keywords(self, grid_file):
        assert "PERMX" not in slice_keywords(grid_file, ["PERMX", "PORO"])


class TestFormatArray:
    def test_collapses_runs(self):
        assert "5*1" in format_array(np.ones(5))

    def test_keeps_singletons_plain(self):
        assert format_array(np.array([1.0, 2.0])).split() == ["1", "2"]

    def test_round_trips_through_read_keyword(self, tmp_path):
        values = np.array([1.0, 1.0, 1.0, 2.5, 2.5, 7.0])
        path = tmp_path / "OUT.INC"
        path.write_text(f"PERMX\n{format_array(values)}\n/\n")
        np.testing.assert_allclose(read_keyword(path, "PERMX"), values)


class TestIncludeResolution:
    def test_unquoted_relative_path(self, tmp_path):
        deck = tmp_path / "D.DATA"
        deck.write_text("GRID\nINCLUDE\n   ACTIVE.INC /\n")
        assert include_files(deck) == [tmp_path / "ACTIVE.INC"]

    def test_quoted_path_with_directories(self, tmp_path):
        deck = tmp_path / "D.DATA"
        deck.write_text("GRID\nINCLUDE\n  'include/GEOMETRY.INC' /\n")
        # The "/" inside the path must not be mistaken for the record terminator.
        assert include_files(deck) == [tmp_path / "include" / "GEOMETRY.INC"]

    def test_terminator_on_its_own_line(self, tmp_path):
        deck = tmp_path / "D.DATA"
        deck.write_text("GRID\nINCLUDE\nmDARCY.INC\n/\n")
        assert include_files(deck) == [tmp_path / "mDARCY.INC"]

    def test_read_deck_keyword_follows_includes(self, tmp_path):
        (tmp_path / "GRID.INC").write_text("ACTNUM\n 3*1 /\n")
        deck = tmp_path / "D.DATA"
        deck.write_text("DIMENS\n 3 1 1 /\nGRID\nINCLUDE\n  'GRID.INC' /\n")

        np.testing.assert_array_equal(read_deck_keyword(deck, "ACTNUM"), [1, 1, 1])
        np.testing.assert_array_equal(read_deck_keyword(deck, "DIMENS"), [3, 1, 1])

    def test_read_deck_keyword_missing(self, tmp_path):
        deck = tmp_path / "D.DATA"
        deck.write_text("DIMENS\n 3 1 1 /\n")
        assert read_deck_keyword(deck, "PERMX") is None

    def test_missing_include_is_skipped(self, tmp_path):
        deck = tmp_path / "D.DATA"
        deck.write_text("DIMENS\n 1 1 1 /\nINCLUDE\n  'nope.INC' /\n")
        np.testing.assert_array_equal(read_deck_keyword(deck, "DIMENS"), [1, 1, 1])


class TestAbsolutiseIncludes:
    def test_an_indented_include_is_made_absolute_too(self, tmp_path):
        """`include_files` accepts leading whitespace before INCLUDE, so the rewrite has to as
        well: an indented one kept its relative name and a copy of the deck could not find it."""
        from runsim.io.grdecl import absolutise_includes, include_files

        (tmp_path / "GRID.INC").write_text("DX\n 1 /\n")
        text = "GRID\n  INCLUDE\n    'GRID.INC' /\nINCLUDE\n  'GRID.INC' /\n"
        (tmp_path / "CASE.DATA").write_text(text)

        out = absolutise_includes(text, tmp_path)

        assert "'GRID.INC'" not in out, out
        assert out.count(f"'{tmp_path / 'GRID.INC'}'") == 2
        assert len(include_files(tmp_path / "CASE.DATA")) == 2
