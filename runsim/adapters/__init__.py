"""
Adapters that run reservoir simulators from an Eclipse deck and return Eclipse result files.

Reading, checking and editing a deck needs numpy only. Writing Eclipse result files needs ``resfo``,
which the ``adapters`` extra installs (``pip install 'runsim[adapters]'``), and each simulator needs
its own package where that adapter runs. Importing this package imports none of them.
"""

from __future__ import annotations

import importlib.util

__all__ = ["missing_extra"]


def missing_extra() -> str:
    """What to install before an adapter can write results, or ``""`` when nothing is missing.

    Asks ``find_spec`` and imports nothing, so it is safe in a readiness check. One function, so
    that every caller says the same sentence.
    """
    if importlib.util.find_spec("resfo") is None:
        return (
            "resfo is not installed, and the adapters write Eclipse result files with it: "
            "pip install 'runsim[adapters]'"
        )
    return ""
