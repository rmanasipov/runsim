"""Tests for reproducing a stored simulation.

A saved summary says what happened. These cover what it takes to make it happen
again -- and, more importantly, to *know* when a rebuild has drifted instead of
quietly getting a different answer.
"""

import json

import numpy as np
import pytest

from runsim.io import RunStore
from runsim.io.provenance import capture, compare_fingerprints, deck_fingerprint
from runsim.io.summary import SummaryData
from runsim.optimize.base import Evaluation, OptimizationResult

try:
    from runsim.cases import get_case
    from runsim.cases.norne import NorneCase

    DECK = NorneCase.deck_path()
except Exception:  # pragma: no cover - depends on the environment
    DECK = None
needs_deck = pytest.mark.skipif(DECK is None, reason="NORNE_NOHYST artifact not available")


@pytest.fixture
def deck_with_include(tmp_path):
    """A tiny deck that pulls in one file, so include tracking can be exercised."""
    include = tmp_path / "GRID.INC"
    include.write_text("PORO\n  100*0.25 /\n")
    deck = tmp_path / "CASE.DATA"
    deck.write_text(f"RUNSPEC\nTITLE\n TEST /\n\nINCLUDE\n  '{include}' /\n\nEND\n")
    return deck, include


class TestCapture:
    def test_it_records_the_code_state(self):
        record = capture()
        assert "commit" in record["code"]
        assert "dirty" in record["code"]

    def test_it_records_the_environment(self):
        record = capture()
        assert record["environment"]["python"]
        assert record["environment"]["platform"]

    def test_a_simulator_contributes_its_version(self):
        class FakeSimulator:
            name = "opm-flow"

            def version(self):
                return "flow 2026.04"

        record = capture(FakeSimulator())
        assert record["environment"]["simulator_version"] == "flow 2026.04"

    def test_a_failing_version_probe_does_not_break_capture(self):
        """Provenance is recorded around a finished run; it must never be the
        thing that loses it."""

        class Broken:
            name = "broken"

            def version(self):
                raise RuntimeError("no binary")

        record = capture(Broken())
        assert "unavailable" in record["environment"]["simulator_version"]

    def test_extras_are_carried(self):
        assert capture(extra={"note": "x"})["extra"] == {"note": "x"}


class TestDeckFingerprint:
    def test_it_keeps_the_deck_text_and_hashes_includes(self, deck_with_include):
        deck, include = deck_with_include
        fingerprint = deck_fingerprint(deck)

        assert "TITLE" in fingerprint["text"]
        assert fingerprint["sha256"]
        assert str(include) in fingerprint["includes"]
        assert len(fingerprint["includes"][str(include)]) == 64  # sha256 hex

    def test_a_missing_include_is_recorded_as_missing(self, tmp_path):
        """Omitting it would make an incomplete deck look complete."""
        deck = tmp_path / "CASE.DATA"
        deck.write_text(f"INCLUDE\n  '{tmp_path / 'absent.inc'}' /\n")
        fingerprint = deck_fingerprint(deck)
        assert fingerprint["includes"][str(tmp_path / "absent.inc")] is None

    def test_identical_decks_compare_equal(self, deck_with_include):
        deck, _ = deck_with_include
        assert compare_fingerprints(deck_fingerprint(deck), deck_fingerprint(deck)) == []

    def test_a_changed_deck_is_detected(self, deck_with_include):
        deck, _ = deck_with_include
        before = deck_fingerprint(deck)
        deck.write_text(deck.read_text().replace("TEST", "OTHER"))
        assert "the .DATA text differs" in compare_fingerprints(before, deck_fingerprint(deck))

    def test_a_changed_include_is_detected(self, deck_with_include):
        """The case that motivates hashing includes at all: the .DATA is
        untouched, so nothing else would notice."""
        deck, include = deck_with_include
        before = deck_fingerprint(deck)
        include.write_text("PORO\n  100*0.30 /\n")
        problems = compare_fingerprints(before, deck_fingerprint(deck))
        assert problems == ["include changed: GRID.INC"]

    def test_includes_are_matched_by_name_not_absolute_path(self, tmp_path):
        """A deck rebuilt into a different directory points at the same files
        through different paths; that is not a difference."""
        problems = compare_fingerprints(
            {"sha256": "x", "includes": {"/a/one/GRID.INC": "abc"}},
            {"sha256": "x", "includes": {"/b/two/GRID.INC": "abc"}},
        )
        assert problems == []


@needs_deck
class TestReproduceARun:
    """The end-to-end promise: a stored run rebuilds, and drift is visible."""

    def _save(self, tmp_path, controls=None):
        case = get_case("norne-co2")
        spec = case.control_spec()
        controls = spec.initial if controls is None else controls
        deck = case.apply_controls(controls, output_dir=tmp_path / "orig", injection_years=2)

        class FakeProblem:
            def __init__(self):
                self.spec = spec
                self.case_options = {"dialect": "opm", "injection_years": 2}
                self.objective_names = ["J"]
                self.history = [
                    Evaluation(
                        0,
                        controls,
                        1.0,
                        True,
                        1.0,
                        values={"J": 1.0},
                        summary=SummaryData(np.array([0.0, 1.0]), {"FGIT": np.zeros(2)}, {}),
                    )
                ]
                self.simulator = None

        result = OptimizationResult(
            optimizer="test",
            case="norne-co2",
            simulator="opm-flow",
            objective="J",
            best_controls=controls,
            best_value=1.0,
            baseline_value=0.0,
            n_evaluations=1,
            wall_time=1.0,
            simulation_time=1.0,
            spec=spec,
        )
        store = RunStore(tmp_path / "store")
        store.save("run", result, FakeProblem(), deck=deck)
        return case, store

    def test_a_stored_run_rebuilds_byte_identically(self, tmp_path):
        case, store = self._save(tmp_path)
        problems = store.load("run").reproduce(case, output_dir=tmp_path / "rebuilt")
        assert problems == []

    def test_the_stored_deck_is_the_deck(self, tmp_path):
        _, store = self._save(tmp_path)
        stored = store.load("run")
        assert "NORNE CO2 STORE" in stored.deck()["text"]
        assert stored.deck()["includes"]
        assert all(len(h) == 64 for h in stored.deck()["includes"].values())

    def test_provenance_travels_with_the_run(self, tmp_path):
        _, store = self._save(tmp_path)
        provenance = store.load("run").provenance()
        assert "commit" in provenance["code"]
        assert provenance["environment"]["python"]

    def test_a_rebuild_with_different_controls_is_flagged(self, tmp_path):
        """Reproduction has to be sensitive to the thing that varies most --
        otherwise it would pass for any candidate in the search."""
        case, store = self._save(tmp_path)
        spec = case.control_spec()
        other = spec.enforce_total(spec.initial * np.linspace(0.6, 1.4, spec.size))
        problems = store.load("run").reproduce(case, controls=other, output_dir=tmp_path / "other")
        assert "the .DATA text differs" in problems

    def test_a_run_without_a_stored_deck_says_so(self, tmp_path):
        """Runs saved before deck capture cannot be verified, and should admit
        it rather than appear to pass."""
        case, store = self._save(tmp_path)
        (store.path("run") / "deck.json").unlink()
        with pytest.raises(ValueError, match="no stored deck"):
            store.load("run").reproduce(case, output_dir=tmp_path / "nope")

    def test_case_options_are_what_drive_the_rebuild(self, tmp_path):
        """The rebuild must use the stored options, not today's defaults."""
        _, store = self._save(tmp_path)
        meta = json.loads((store.path("run") / "meta.json").read_text())
        assert meta["case_options"]["injection_years"] == 2
