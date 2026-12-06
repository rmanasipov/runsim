"""open-darts as a reservoir simulator: Eclipse deck in, Eclipse result files out. Needs the ``open-darts`` package."""

from runsim_adapters.opendarts.runner import OpenDartsError, available, run

__all__ = ["OpenDartsError", "available", "run"]
