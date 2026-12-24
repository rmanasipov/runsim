"""DuMux adapter without DuMux: the input file, the runner against a fake application, and the result reader."""

from __future__ import annotations

import stat
import sys
import textwrap

import numpy as np
import pytest

from runsim.adapters import cells, deck, testcases
from runsim.adapters.dumux import DumuxError, collect, prepare, run, write_input
from runsim.adapters.dumux.runner import find_binary

DAY = 86400.0


def parsed(tmp_path, **kw):
    path = testcases.write(tmp_path, n=kw.pop("n", (3, 3, 2)), **kw)
    return deck.parse(path), path


# ── input file ────────────────────────────────────────────────────────────────


def read_ini(path):
    out, section = {}, ""
    for line in path.read_text().splitlines():
        line = line.strip()
        if line.startswith("["):
            section = line[1:-1]
        elif "=" in line:
            k, v = line.split("=", 1)
            out[f"{section}.{k.strip()}"] = v.strip()
    return out


def test_input_file_has_the_case_in_si(tmp_path):
    case, path = parsed(tmp_path, inj_rate=200.0, prod_bhp=250.0)
    params, names = write_input(case, path, tmp_path)
    ini = read_ini(params)
    assert names == {"W0": "INJ", "W1": "PROD"}
    assert (
        ini["Grid.File"] == "WO.DATA" and ini["Output.Directory"] == "."
    )  # relative: mountable anywhere
    assert (
        float(ini["0.Component.SurfaceDensity"]) == 1000
        and float(ini["1.Component.SurfaceDensity"]) == 850
    )
    assert float(ini["0.Component.ReferencePressure"]) == 300e5 and float(
        ini["0.Component.LiquidDynamicViscosity"]
    ) == pytest.approx(4e-4)
    assert float(ini["0.Component.Compressibility"]) == pytest.approx(4.5e-10)  # 1/bar -> 1/Pa
    assert float(ini["SpatialParams.RockCompressibility"]) == pytest.approx(4.5e-10)
    assert (
        ini["SpatialParams.SwData"].split()[0] == "0.2"
        and ini["SpatialParams.SwData"].split()[-1] == "1"
    )
    assert float(ini["Report.Times"].split()[0]) == 100 * DAY
    assert ini["Wells.W0.Type"] == "injector" and ini["Wells.W1.Type"] == "producer"
    assert (
        ini["Wells.W0.Cells"] == "0 9" and ini["Wells.W1.Cells"] == "8 17"
    )  # (1,1,k) and (3,3,k) of a 3x3x2 grid
    assert float(ini["Events.Target"].split()[0]) == pytest.approx(200 / DAY)  # sm3/day -> sm3/s
    assert float(ini["Events.Target"].split()[1]) == 250e5  # a BHP target in Pa
    assert ini["Events.Mode"] == "RATE BHP" and ini["Events.Status"] == "OPEN OPEN"


def test_well_depths_and_reference_depth(tmp_path):
    case, path = parsed(tmp_path, top=2000.0, dz=10.0)
    ini = read_ini(write_input(case, path, tmp_path)[0])
    assert [float(x) for x in ini["Wells.W0.Depth"].split()] == [2005.0, 2015.0]
    assert float(ini["Wells.W0.RefDepth"]) == 2005.0  # the first (top) connection


def test_well_index_matches_peaceman(tmp_path):
    case, path = parsed(tmp_path, dx=50.0, dy=50.0, dz=10.0, perm=100.0)
    ini = read_ini(write_input(case, path, tmp_path)[0])
    expected = cells.peaceman_wi(case, cells.corner_points(case.grid))["INJ"]
    assert [float(x) for x in ini["Wells.W0.WI"].split()] == pytest.approx(list(expected))


def test_control_changes_become_events(tmp_path):
    case, path = parsed(
        tmp_path,
        more_schedule="WCONINJE\n 'INJ' 'WATER' 'OPEN' 'RATE' 100 1* 400 /\n/\nWELOPEN\n 'PROD' 'SHUT' /\n/\nTSTEP\n 5*100 /\n",
    )
    ini = read_ini(write_input(case, path, tmp_path)[0])
    assert [float(t) for t in ini["Events.Time"].split()] == [0.0, 0.0, 1000 * DAY, 1000 * DAY]
    assert ini["Events.Well"] == "W0 W1 W0 W1" and ini["Events.Status"] == "OPEN OPEN OPEN SHUT"


def test_the_deck_must_be_inside_the_work_directory(tmp_path):
    case, path = parsed(tmp_path / "deck")
    with pytest.raises(deck.DeckError, match="must be inside the work directory"):
        write_input(case, path, tmp_path / "elsewhere")


@pytest.mark.parametrize(
    "old, new, message",
    [
        ("METRIC", "FIELD", "unit system FIELD is not supported"),
        ("'WATER' 'OPEN' 'RATE'", "'WATER' 'OPEN' 'RESV'", "control mode RESV"),
    ],
)
def test_what_dumux_cannot_take_is_refused(tmp_path, old, new, message):
    text = testcases.water_oil(n=(3, 3, 1)).replace(old, new, 1)
    p = tmp_path / "X.DATA"
    p.write_text(text)
    with pytest.raises(deck.DeckError, match=message):
        write_input(deck.parse(p), p, tmp_path)


# ── the runner against a fake application ─────────────────────────────────────

FAKE = textwrap.dedent("""\
    import sys, pathlib
    n_reports = {n_reports}
    cells = {cells}
    for i in range(1, n_reports + 1):
        with open(f"state_{{i}}.txt", "w") as f:
            for c in cells:
                f.write(f"{{c}} {{3.0e7 - 1e5 * i}} {{0.2 + 0.05 * i}} {{0.0}}\\n")
        with open("wells.txt", "a") as f:
            f.write(f"{{i}} {{i * 8640000.0}} W0 injector {{3.1e7}} {{200 / 86400}} 0 0\\n")
            f.write(f"{{i}} {{i * 8640000.0}} W1 producer {{2.5e7}} {{1 / 86400}} {{150 / 86400}} 0\\n")
        print(f"Report step {{i}}/{{n_reports}}: t = {{i * 100}}.000 days", flush=True)
    sys.exit({code})
""")


def fake_binary(tmp_path, case, code=0, n_reports=None):
    script = tmp_path / "fake_app.py"
    n = n_reports if n_reports is not None else len(case.report_times)
    script.write_text(FAKE.format(n_reports=n, cells=list(range(case.grid.n)), code=code))
    return [sys.executable, str(script)]


def test_run_reads_the_results_of_a_fake_application(tmp_path):
    case, path = parsed(tmp_path / "in", n=(3, 3, 2))
    lines = []
    exp = run(path, tmp_path / "work", binary=fake_binary(tmp_path, case), on_line=lines.append)
    assert exp.n_steps == 10 and exp.n_active == 18 and exp.phases == ["water", "oil"]
    assert any(ln.startswith("Report step 10/10") for ln in lines) and lines[0].startswith(
        "Starting DuMux"
    )
    assert exp.pressure.shape == (10, 18) and exp.saturation.shape == (10, 2, 18)
    assert exp.pressure[0, 0] == pytest.approx(3.0e7 - 1e5) and exp.saturation[
        0, 0, 0
    ] == pytest.approx(0.25)
    assert np.allclose(exp.saturation.sum(axis=1), 1.0)
    assert exp.well_series["INJ"]["WWIR"][0] == pytest.approx(200.0)  # m3/s -> sm3/day
    assert exp.well_series["PROD"]["WOPR"][0] == pytest.approx(150.0) and exp.well_series["PROD"][
        "WBHP"
    ][0] == pytest.approx(250.0)
    assert exp.field_series["FOPR"][0] == pytest.approx(150.0) and exp.field_series["FWIR"][
        0
    ] == pytest.approx(200.0)
    assert exp.days.tolist() == [100.0 * i for i in range(1, 11)]
    assert set(exp.field_series) >= {
        "FOPT",
        "FWPT",
        "FWIT",
    }  # the writer integrates these from the rates


def test_a_field_deck_comes_back_in_field_units(tmp_path):
    case, path = parsed(tmp_path / "in", units="field")
    exp = run(path, tmp_path / "work", binary=fake_binary(tmp_path, case))
    assert exp.unit_system == "field"
    assert exp.well_series["INJ"]["WWIR"][0] == pytest.approx(
        200.0 / 0.158987294928
    )  # sm3/day -> stb/day
    assert exp.well_series["PROD"]["WBHP"][0] == pytest.approx(
        250.0 / 0.06894757293168361
    )  # bar -> psia
    assert exp.pressure[0, 0] == pytest.approx(3.0e7 - 1e5)  # arrays stay SI
    ini = read_ini(tmp_path / "work" / "params.input")
    assert float(ini["Deck.PressureToBar"]) == pytest.approx(
        0.06894757293168361
    )  # the application reads PRESSURE raw
    assert float(ini["Events.Target"].split()[0]) == pytest.approx(
        200 / DAY, rel=1e-6
    )  # and the schedule is converted here


def test_a_metric_deck_needs_no_pressure_factor(tmp_path):
    case, path = parsed(tmp_path / "in")
    ini = read_ini(write_input(case, path, tmp_path / "in")[0])
    assert float(ini["Deck.PressureToBar"]) == 1.0


def test_run_stages_the_deck_and_runs_in_the_work_directory(tmp_path):
    case, path = parsed(tmp_path / "in")
    run(path, tmp_path / "work", binary=fake_binary(tmp_path, case))
    assert (tmp_path / "work" / "deck" / "WO.DATA").is_file() and (
        tmp_path / "work" / "params.input"
    ).is_file()
    assert (
        read_ini(tmp_path / "work" / "params.input")["Grid.File"] == "deck/WO.DATA"
    )  # relative to the run directory


def test_a_failing_application_reports_its_own_message(tmp_path):
    case, path = parsed(tmp_path / "in")
    script = tmp_path / "boom.py"
    script.write_text(
        "import sys\nprint('Dune reported error: Dune::InvalidStateException [x]: well W0 is connected to inactive cell 4')\nsys.exit(1)\n"
    )
    with pytest.raises(DumuxError, match="well W0 is connected to inactive cell 4"):
        run(path, tmp_path / "work", binary=[sys.executable, str(script)])


def test_a_crash_without_a_message_still_says_something(tmp_path):
    case, path = parsed(tmp_path / "in")
    script = tmp_path / "quiet.py"
    script.write_text("import sys\nsys.exit(3)\n")
    with pytest.raises(DumuxError, match="exit code 3"):
        run(path, tmp_path / "work", binary=[sys.executable, str(script)])


def test_missing_results_are_a_dumux_error_not_a_stack_trace(tmp_path):
    case, path = parsed(tmp_path / "in")
    with pytest.raises(DumuxError, match="results could not be read"):
        run(
            path, tmp_path / "work", binary=fake_binary(tmp_path, case, n_reports=4)
        )  # reports 5..10 never written


def test_stale_results_from_a_previous_run_are_not_read(tmp_path):
    case, path = parsed(tmp_path / "in")
    work = tmp_path / "work"
    run(path, work, binary=fake_binary(tmp_path, case))
    prepared = prepare(path, work)
    assert not list(work.glob("state_*.txt")) and not (work / "wells.txt").exists()
    with pytest.raises(DumuxError):
        collect(prepared)


def test_binary_lookup(monkeypatch, tmp_path):
    monkeypatch.delenv("RUNSIM_DUMUX_BIN", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(DumuxError, match="RUNSIM_DUMUX_BIN") as missing:
        find_binary()
    assert "runsim_dumux_wo" in str(missing.value)
    assert "simulators/dumux/native" in str(missing.value), (
        "it has to say where the application comes from"
    )
    exe = tmp_path / "runsim_dumux_wo"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    assert find_binary() == [str(exe)]
    monkeypatch.setenv("RUNSIM_DUMUX_BIN", "podman run --rm img")
    assert find_binary() == ["podman", "run", "--rm", "img"]
    assert find_binary(["x", "y"]) == ["x", "y"] and find_binary("z") == ["z"]


def test_a_relative_path_is_made_absolute(monkeypatch, tmp_path):
    """The run starts in its work directory, where a path relative to the caller's leads elsewhere."""
    exe = tmp_path / "build" / "run.sh"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RUNSIM_DUMUX_BIN", "build/run.sh --flag build/other")

    assert find_binary() == [str(exe), "--flag", "build/other"]
    assert find_binary("./build/run.sh") == [str(exe)]


@pytest.mark.parametrize("named", ["", "runsim_dumux_wo --flag"])
def test_a_program_on_a_relative_path_entry_is_made_absolute(monkeypatch, tmp_path, named):
    exe = tmp_path / "build" / "runsim_dumux_wo"
    exe.parent.mkdir()
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PATH", "build")
    monkeypatch.setenv("RUNSIM_DUMUX_BIN", named)

    assert find_binary()[0] == str(exe)


# ── the real application, when one is available ───────────────────────────────


@pytest.mark.skipif(
    not __import__("os").environ.get("RUNSIM_DUMUX_BIN"),
    reason="set RUNSIM_DUMUX_BIN to a command that starts runsim_dumux_wo",
)
@pytest.mark.parametrize(
    "units, scale_oil, scale_bhp",
    [("metric", 1.0, 1.0), ("field", 1 / 0.158987294928, 1 / 0.06894757293168361)],
)
def test_real_run_matches_opm_flow_on_the_reference_deck(tmp_path, units, scale_oil, scale_bhp):
    """OPM Flow 2026.04 on this deck: FOPT 173357 sm3, FWIT 200000 sm3, injector BHP 296.9 bar after 1000 days."""
    from runsim.adapters.eclipse.writer import recompute_totals

    path = testcases.write(tmp_path / "in", kind="corner_point", n=(10, 10, 3), units=units)
    exp = run(path, tmp_path / "work")
    days = exp.days
    fopt = recompute_totals(
        {"FOPR": exp.field_series["FOPR"], "FOPT": exp.field_series["FOPT"]}, days
    )["FOPT"][-1]
    fwit = recompute_totals(
        {"FWIR": exp.field_series["FWIR"], "FWIT": exp.field_series["FWIT"]}, days
    )["FWIT"][-1]
    assert fopt == pytest.approx(173357 * scale_oil, rel=0.005) and fwit == pytest.approx(
        200000 * scale_oil, rel=0.001
    )
    assert exp.well_series["INJ"]["WBHP"][-1] == pytest.approx(296.9 * scale_bhp, rel=0.01)
    assert exp.well_series["PROD"]["WBHP"][-1] == pytest.approx(250.0 * scale_bhp)


# ── three-phase ───────────────────────────────────────────────────────────────


def gas_case(tmp_path, **kw):
    kw.setdefault("disgas", False)
    kw.setdefault("n", (3, 3, 2))
    path = testcases.write_three_phase(tmp_path, **kw)
    return deck.parse(path), path


def test_a_gas_deck_input_has_the_gas_tables_and_phase(tmp_path):
    case, path = gas_case(tmp_path, inj_phase="GAS", inj_rate=50000.0)
    ini = read_ini(write_input(case, path, tmp_path)[0])
    assert ini["Deck.Phases"] == "3"
    assert ini["2.Component.SurfaceDensity"] == "0.9" and ini["2.Component.Name"] == "gas"
    p = [float(x) for x in ini["2.Component.PressureData"].split()]
    assert p[0] == pytest.approx(1.01325e5) and p == sorted(p)  # bar -> Pa, ascending
    assert [float(x) for x in ini["2.Component.BgData"].split()][1] == pytest.approx(1.05 / 5.0)
    assert [float(x) for x in ini["2.Component.ViscosityData"].split()][0] == pytest.approx(
        (0.012 + 0.00012 * 1.01325) * 1e-3
    )
    assert (
        ini["SpatialParams.SgData"].split()[0] == "0"
        and ini["SpatialParams.SgData"].split()[-1] == "0.79"
    )
    assert (
        len(ini["SpatialParams.KrgData"].split())
        == len(ini["SpatialParams.KrogData"].split())
        == 10
    )
    assert (
        ini["Events.Phase"] == "GAS GAS" or ini["Events.Phase"].split()[0] == "GAS"
    )  # the injector injects gas
    assert float(ini["Events.Target"].split()[0]) == pytest.approx(
        50000.0 / DAY
    )  # sm3/day of gas -> sm3/s


def test_a_water_oil_deck_says_two_phases(tmp_path):
    case, path = parsed(tmp_path)
    ini = read_ini(write_input(case, path, tmp_path)[0])
    assert (
        ini["Deck.Phases"] == "2"
        and "2.Component.Name" not in ini
        and "SpatialParams.SgData" not in ini
    )


@pytest.mark.parametrize(
    "kw, message",
    [
        ({"disgas": True}, "unsupported keyword DISGAS"),
    ],
)
def test_what_the_three_phase_application_cannot_take_is_refused(tmp_path, kw, message):
    case, path = gas_case(tmp_path, **kw)
    with pytest.raises(deck.DeckError, match=message):
        write_input(case, path, tmp_path)


def test_a_dead_oil_table_other_than_pvcdo_is_refused(tmp_path):
    case, path = gas_case(tmp_path)
    case.pvcdo = None
    with pytest.raises(deck.DeckError, match="takes PVCDO"):
        write_input(case, path, tmp_path)


def test_gas_results_become_a_three_phase_export(tmp_path):
    from runsim.adapters.dumux import collect

    case, path = gas_case(tmp_path / "in", inj_phase="GAS", inj_rate=50000.0)
    prepared = prepare(path, tmp_path / "work")
    work = prepared.work_dir
    n = case.grid.n
    for i in range(1, 11):
        (work / f"state_{i}.txt").write_text(
            "".join(f"{c} 2.5e7 0.2 {0.01 * i}\n" for c in range(n))
        )
    (work / "wells.txt").write_text(
        "".join(
            f"{i} {i * 8640000.0} W0 injector 3.0e7 0 0 {50000 / 86400}\n{i} {i * 8640000.0} W1 producer 2.5e7 {1 / 86400} {100 / 86400} {20000 / 86400}\n"
            for i in range(1, 11)
        )
    )
    exp = collect(prepared)
    assert exp.phases == ["water", "oil", "gas"] and exp.saturation.shape == (10, 3, n)
    assert exp.saturation[3, 2, 0] == pytest.approx(0.04) and exp.saturation[
        3, 1, 0
    ] == pytest.approx(0.76)
    assert np.allclose(exp.saturation.sum(axis=1), 1.0)
    assert (
        exp.well_series["INJ"]["WGIR"][0] == pytest.approx(50000.0)
        and "WWIR" not in exp.well_series["INJ"]
    )
    prod = exp.well_series["PROD"]
    assert (
        prod["WGPR"][0] == pytest.approx(20000.0)
        and prod["WOPR"][0] == pytest.approx(100.0)
        and prod["WWPR"][0] == pytest.approx(1.0)
    )
    assert exp.field_series["FGIR"][0] == pytest.approx(50000.0) and exp.field_series["FGOR"][
        0
    ] == pytest.approx(200.0)
    assert {"FGPT", "FGIT", "WGPT"} <= set(exp.field_series) | set(prod)


def test_the_binary_name_depends_on_the_phases(monkeypatch, tmp_path):
    monkeypatch.delenv("RUNSIM_DUMUX_BIN", raising=False)
    for name in ("runsim_dumux_wo", "runsim_dumux_wog"):
        exe = tmp_path / name
        exe.write_text("#!/bin/sh\n")
        exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", str(tmp_path))
    assert find_binary()[0].endswith("runsim_dumux_wo") and find_binary(three_phase=True)[
        0
    ].endswith("runsim_dumux_wog")


@pytest.mark.skipif(
    not __import__("os").environ.get("RUNSIM_DUMUX_BIN"),
    reason="set RUNSIM_DUMUX_BIN to a command that starts runsim_dumux",
)
@pytest.mark.parametrize(
    "units, scale_oil, scale_gas, scale_bhp",
    [
        ("metric", 1.0, 1.0, 1.0),
        ("field", 1 / 0.158987294928, 1 / 28.316846592, 1 / 0.06894757293168361),
    ],
)
def test_real_gas_flood_is_close_to_opm_flow(tmp_path, units, scale_oil, scale_gas, scale_bhp):
    """
    OPM Flow 2026.04, dead oil with a gas injector (50000 sm3/day) for 1000 days, producer at 150 bar:
    FOPT 184322 sm3, FGPT 18.84e6 sm3, FGIT 50e6 sm3, injector BHP 168.7 bar. DuMux is within about 5 %.
    """
    from runsim.adapters.eclipse.writer import recompute_totals

    path = testcases.write_three_phase(
        tmp_path / "in",
        kind="corner_point",
        n=(10, 10, 3),
        disgas=False,
        inj_phase="GAS",
        inj_rate=50000.0,
        prod_bhp=150.0,
        units=units,
    )
    exp = run(path, tmp_path / "work")
    fs, days = exp.field_series, exp.days
    total = lambda rate, tot: recompute_totals({rate: fs[rate], tot: fs[tot]}, days)[tot][-1]  # noqa: E731
    assert exp.phases == ["water", "oil", "gas"] and exp.unit_system == units
    assert total("FOPR", "FOPT") == pytest.approx(184322 * scale_oil, rel=0.08)
    assert total("FGPR", "FGPT") == pytest.approx(18.84e6 * scale_gas, rel=0.1)
    assert total("FGIR", "FGIT") == pytest.approx(50e6 * scale_gas, rel=0.001)
    assert exp.well_series["INJ"]["WBHP"][-1] == pytest.approx(168.7 * scale_bhp, rel=0.03)
    assert exp.well_series["PROD"]["WBHP"][-1] == pytest.approx(150.0 * scale_bhp)


# ── inter-block fluxes for streamlines ────────────────────────────────────────

FAKE_FLUX = FAKE.replace(
    """    print(f"Report step""",
    """    with open(f"flux_{{i}}.txt", "w") as f:
        f.write(f"0 1 {{2.0 * i / 86400}} {{0.5 * i / 86400}} 0\\n")      # cell a, cell b, water, oil, gas: m3/s
        f.write(f"1 2 {{1.0 * i / 86400}} {{0.25 * i / 86400}} 0\\n")
    print(f"Report step""",
)


def test_fluxes_written_by_the_application_become_connections_and_wells(tmp_path):
    case, path = parsed(tmp_path / "in", n=(3, 3, 2))
    script = tmp_path / "fake_flux.py"
    script.write_text(
        FAKE_FLUX.format(n_reports=len(case.report_times), cells=list(range(case.grid.n)), code=0)
    )
    exp = run(path, tmp_path / "work", binary=[sys.executable, str(script)])
    assert exp.conn_cells.tolist() == [
        [0, 1],
        [1, 2],
    ]  # indices into the active cells (here: all 18, natural order)
    assert exp.conn_flux.shape == (10, 2, 2)  # steps, phases (water, oil), connections
    assert exp.conn_flux[0, 0, 0] == pytest.approx(2.0 / DAY) and exp.conn_flux[
        2, 1, 1
    ] == pytest.approx(0.75 / DAY)
    assert set(exp.wells) == {"INJ", "PROD"}
    assert exp.wells["INJ"].kind == "injector" and exp.wells["INJ"].ijk.tolist() == [
        [0, 0, 0],
        [0, 0, 1],
    ]
    assert exp.wells["PROD"].kind == "producer" and exp.wells["PROD"].ijk.tolist() == [
        [2, 2, 0],
        [2, 2, 1],
    ]


def test_an_application_that_writes_no_fluxes_still_gives_results_without_flow_output(tmp_path):
    case, path = parsed(tmp_path / "in", n=(3, 3, 2))
    exp = run(path, tmp_path / "work", binary=fake_binary(tmp_path, case))
    assert exp.conn_cells is None and exp.conn_flux is None and exp.n_steps == 10
    assert set(exp.wells) == {"INJ", "PROD"}  # the wells are known from the deck either way


@pytest.mark.skipif(
    not __import__("os").environ.get("RUNSIM_DUMUX_BIN"),
    reason="set RUNSIM_DUMUX_BIN to a command that starts runsim_dumux_wo",
)
def test_real_run_flows_agree_with_opm_flow_on_a_column(tmp_path):
    """The 3 x 1 x 1 column of tests/data/flores_3x1x1 (OPM Flow 2026.04): 206 rm3/day through both faces, to within compressibility."""
    from pathlib import Path

    from runsim.adapters.eclipse.writer import write_eclipse

    read_opm = pytest.importorskip("runsim.adapters.streamlines.read_opm")

    src = Path(__file__).parent / "data" / "flores_3x1x1" / "WO.DATA"
    (tmp_path / "in").mkdir()
    (tmp_path / "in" / "WO.DATA").write_text(src.read_text())
    exp = run(tmp_path / "in" / "WO.DATA", tmp_path / "work")
    write_eclipse(exp, tmp_path / "out")
    f = read_opm.read_flux_field(tmp_path / "out", step=2)
    assert f.nc == 3 and f.nf == 2
    assert np.allclose(f.flux, 206.0, rtol=0.03), f.flux
    assert [w.name for w in f.wells] == ["INJ", "PROD"]
    assert np.abs(f.residual()).max() < 8.0  # compressibility only


def test_fluxes_are_dropped_not_mixed_when_the_connections_change_between_reports(tmp_path):
    from runsim.adapters.dumux.results import _read_fluxes

    cells_g = np.arange(4)
    (tmp_path / "flux_1.txt").write_text("0 1 1.0 0.1 0\n1 2 1.0 0.1 0\n")
    (tmp_path / "flux_2.txt").write_text(
        "0 1 2.0 0.2 0\n2 3 2.0 0.2 0\n"
    )  # a different second connection
    assert _read_fluxes(tmp_path, 2, cells_g, 2) == (None, None)
    (tmp_path / "flux_2.txt").write_text("0 1 2.0 0.2 0\n1 2 2.0 0.2 0\n")
    cells, flux = _read_fluxes(tmp_path, 2, cells_g, 2)
    assert (
        cells.tolist() == [[0, 1], [1, 2]]
        and flux.shape == (2, 2, 2)
        and flux[1, 0, 1] == 2.0
        and flux[1, 1, 0] == 0.2
    )
