"""Well control events of a deck resolved into plain controls, in the deck's (metric) units."""

from __future__ import annotations

from dataclasses import dataclass

from runsim.adapters.deck import DeckCase, DeckError

NO_LIMIT_BAR = 1e30


@dataclass(frozen=True)
class Control:
    time: float  # days from START
    well: str
    injector: bool
    status: str  # OPEN | SHUT
    mode: str  # injector: RATE | BHP;  producer: ORAT | LRAT | GRAT | BHP
    target: float  # sm3/day for rates (gas too), bar for BHP
    limit: float  # bar: injector maximum, producer minimum
    phase: str = "WATER"  # injector: what it injects (WATER | GAS)


def resolve_controls(case: DeckCase) -> list[Control]:
    """One full control per event; WELOPEN keeps the control a well already had. Refuses what no adapter supports."""
    current: dict[str, Control] = {}
    out: list[Control] = []
    for ev in case.events:
        f = ev.fields
        if ev.keyword == "WCONINJE":
            if f["phase"] not in ("WATER", "GAS"):
                raise DeckError(
                    f"WCONINJE: injection of {f['phase']} is not supported (water or gas)"
                )
            if f["mode"] == "RATE":
                ctl = Control(
                    ev.time,
                    ev.well,
                    True,
                    f["status"],
                    "RATE",
                    f["rate"],
                    f["bhp"] if f["bhp"] is not None else NO_LIMIT_BAR,
                    f["phase"],
                )
            elif f["mode"] == "BHP":
                ctl = Control(
                    ev.time, ev.well, True, f["status"], "BHP", f["bhp"], f["bhp"], f["phase"]
                )
            else:
                raise DeckError(
                    f"WCONINJE: control mode {f['mode']} is not supported (RATE or BHP)"
                )
        elif ev.keyword == "WCONPROD":
            bhp = f["bhp"] if f["bhp"] is not None else 1.01325
            mode = f["mode"]
            if mode in ("ORAT", "LRAT", "GRAT"):
                target = f[mode.lower()]
                if target is None:
                    raise DeckError(f"WCONPROD: {mode} control without a {mode} target")
                ctl = Control(ev.time, ev.well, False, f["status"], mode, target, bhp)
            elif mode == "BHP":
                ctl = Control(ev.time, ev.well, False, f["status"], "BHP", bhp, bhp)
            else:
                raise DeckError(
                    f"WCONPROD: control mode {mode} is not supported (ORAT, LRAT, GRAT or BHP)"
                )
        else:  # WELOPEN
            if ev.well not in current:
                raise DeckError(f"WELOPEN for well {ev.well} before it has a control")
            prev = current[ev.well]
            ctl = Control(
                ev.time,
                ev.well,
                prev.injector,
                f["status"],
                prev.mode,
                prev.target,
                prev.limit,
                prev.phase,
            )
        if ctl.status not in ("OPEN", "SHUT", "STOP"):
            raise DeckError(f"well status {ctl.status} is not supported")
        if ctl.status != "OPEN":
            ctl = Control(
                ctl.time,
                ctl.well,
                ctl.injector,
                "SHUT",
                ctl.mode,
                ctl.target,
                ctl.limit,
                ctl.phase,
            )
        current[ev.well] = ctl
        out.append(ctl)
    return out
