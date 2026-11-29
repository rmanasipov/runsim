"""DuMux (with opm-grid's CpGrid) as a reservoir simulator: Eclipse deck in, Eclipse result files out."""

from runsim_adapters.dumux.inputs import write_input
from runsim_adapters.dumux.results import read_results
from runsim_adapters.dumux.runner import (
    BINARY_NAME,
    BINARY_NAME_GAS,
    DumuxError,
    Prepared,
    collect,
    failure_message,
    prepare,
    run,
)

__all__ = [
    "BINARY_NAME",
    "BINARY_NAME_GAS",
    "DumuxError",
    "Prepared",
    "collect",
    "failure_message",
    "prepare",
    "read_results",
    "run",
    "write_input",
]
