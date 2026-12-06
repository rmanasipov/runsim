"""Reading and writing the file formats reservoir simulators speak.

* :mod:`runsim.io.grdecl` -- GRDECL / Eclipse deck text utilities.
* :mod:`runsim.io.summary` -- :class:`SummaryData`, one shape for both simulators.
* :mod:`runsim.io.fields` -- per-cell reservoir state (saturations, pressure, PORV),
  which a summary cannot give.
* :mod:`runsim.io.results` -- :class:`RunResult` and cross-simulator comparison.
* :mod:`runsim.io.store` -- saving finished optimization runs so a notebook can
  load them instead of re-simulating.
* :mod:`runsim.io.provenance` -- what a stored run needs before a rebuild can
  be verified rather than assumed.
"""

from runsim.io.fields import FieldReader, cell_field, pore_volume
from runsim.io.grdecl import (
    absolutise_includes,
    format_array,
    include_files,
    keyword_span,
    read_deck_keyword,
    read_keyword,
    slice_keywords,
    write_keyword,
)
from runsim.io.provenance import capture, compare_fingerprints, deck_fingerprint
from runsim.io.results import RunResult, compare_series, results_table
from runsim.io.store import RunStore, StoredRun
from runsim.io.summary import SummaryData

__all__ = [
    "FieldReader",
    "cell_field",
    "pore_volume",
    "absolutise_includes",
    "SummaryData",
    "RunResult",
    "RunStore",
    "StoredRun",
    "capture",
    "deck_fingerprint",
    "compare_fingerprints",
    "compare_series",
    "results_table",
    "read_keyword",
    "read_deck_keyword",
    "include_files",
    "keyword_span",
    "slice_keywords",
    "format_array",
    "write_keyword",
]
