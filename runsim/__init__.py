"""runsim -- run reservoir models through several simulators and compare them.

The package is organised by concern:

* :mod:`runsim.simulators` -- *how* to run a deck (OPM Flow, JutulDarcy, DuMux).
* :mod:`runsim.cases` -- *what* to run (Egg, Brugge, Norne, Johansen, Sleipner),
  including how a control vector becomes a deck.
* :mod:`runsim.optimize` -- *how* to search a control space, with several
  interchangeable backends.
* :mod:`runsim.io` -- deck and summary file handling, plus the shared result type.
* :mod:`runsim.viz` -- comparison and optimization figures.
* :mod:`runsim.config` -- where data is read from and results are written to.

The names below are the common ones; anything else is a submodule import away.
"""

from runsim.config import default_datasets_dir, default_output_dir
from runsim.io.results import RunResult, compare_series, results_table
from runsim.io.summary import SummaryData
from runsim.simulators import SIMULATORS, Simulator, make_simulator
from runsim.simulators.dumux import DuMux
from runsim.simulators.jutuldarcy import JutulDarcy
from runsim.simulators.opm import OPMFlow

__version__ = "0.2.0.dev0"
__all__ = [
    "Simulator",
    "OPMFlow",
    "JutulDarcy",
    "DuMux",
    "SIMULATORS",
    "make_simulator",
    "RunResult",
    "SummaryData",
    "compare_series",
    "results_table",
    "default_datasets_dir",
    "default_output_dir",
]
