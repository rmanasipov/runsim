"""Phase fluxes between cells reconstructed from open-darts' state: TPFA, upwind on each phase's potential, gravity, capillary pressure."""

import numpy as np
import pytest

from runsim_adapters.opendarts.common import phase_fluxes

G = 9.80665


class FakeMesh:
    def __init__(self, m, p, tran, nres):
        self.block_m, self.block_p, self.tran, self.n_res_blocks = m, p, tran, nres


class FakeContainer:
    """Two phases (wat, oil): evaluate(state) fills kr, mu, dens, pc from the state's z (water fraction) like a simple model."""

    phases_name = ["wat", "oil"]
    nph = 2

    def __init__(self, pc=0.0):
        self.kr = np.zeros(2)
        self.mu = np.zeros(2)
        self.dens = np.zeros(2)
        self.pc = np.zeros(2)  # noqa: E702
        self.pc_value = pc

    def evaluate(self, state):
        sw = float(state[1])
        self.kr[:] = [sw**2, (1 - sw) ** 2]
        self.mu[:] = [0.5, 2.0]
        self.dens[:] = [1000.0, 800.0]
        self.pc[:] = [0.0, -self.pc_value * (1 - sw)]  # p_oil = p - pc[1]


class FakePhysics:
    def __init__(self, x, container, n_vars=2):
        self.engine = type("E", (), {"X": x})()
        self.n_vars = n_vars
        self.property_containers = {0: container}


class FakeModel:
    def __init__(self, x, tran, pairs, nres, container):
        m = np.array(
            [a for a, _ in pairs] + [b for _, b in pairs] + [nres]
        )  # both directions and a well block
        p = np.array([b for _, b in pairs] + [a for a, _ in pairs] + [0])
        t = np.array(list(tran) * 2 + [99.0])
        self.reservoir = type("R", (), {"mesh": FakeMesh(m, p, t, nres)})()
        self.physics = FakePhysics(np.asarray(x, dtype=float).ravel(), container)


def two_cells(sw=(0.5, 0.5), p=(300.0, 290.0), depth=(2000.0, 2000.0), pc=0.0):
    x = [[p[0], sw[0]], [p[1], sw[1]]]
    return phase_fluxes(FakeModel(x, [8.0], [(0, 1)], 2, FakeContainer(pc)), np.array(depth))


def test_flow_goes_from_high_to_low_pressure_with_the_mobility_of_the_upstream_cell():
    cells, flux, phases = two_cells(sw=(0.8, 0.2))
    assert cells.tolist() == [[0, 1]] and phases == ["wat", "oil"]
    # water: T * kr_w(up = cell 0, sw 0.8) / mu_w * dp = 8 * 0.64 / 0.5 * 10 = 102.4 m3/day; oil: 8 * 0.04 / 2 * 10 = 1.6
    assert flux[0, 0] * 86400 == pytest.approx(102.4) and flux[1, 0] * 86400 == pytest.approx(1.6)


def test_a_reversed_pressure_difference_reverses_the_flux_and_the_upstream_cell():
    _, flux, _ = two_cells(sw=(0.8, 0.2), p=(290.0, 300.0))
    assert flux[0, 0] * 86400 == pytest.approx(
        -8 * 0.04 / 0.5 * 10
    )  # upstream is now cell 1 (sw 0.2)


def test_gravity_pulls_the_heavier_phase_down_and_each_phase_has_its_own_upstream_cell():
    # equal pressures, cell 1 is 10 m deeper: dp_grav = rho g dz * 1e-5 bar = 0.98 bar for water, 0.78 for oil; both flow to cell 1
    _, flux, _ = two_cells(sw=(0.5, 0.5), p=(300.0, 300.0), depth=(2000.0, 2010.0))
    assert flux[0, 0] * 86400 == pytest.approx(8 * 0.25 / 0.5 * (1000 * G * 10 * 1e-5), rel=1e-9)
    assert flux[1, 0] * 86400 == pytest.approx(8 * 0.25 / 2.0 * (800 * G * 10 * 1e-5), rel=1e-9)


def test_capillary_pressure_shifts_the_oil_phase_pressure():
    _, f0, _ = two_cells(sw=(0.2, 0.8), p=(300.0, 300.0), pc=0.0)
    _, f1, _ = two_cells(sw=(0.2, 0.8), p=(300.0, 300.0), pc=1.0)
    assert f0[1, 0] == 0.0
    # the fake gives pc[1] = -(1 - sw): cell 0 (sw 0.2) -0.8, cell 1 (sw 0.8) -0.2; oil pressure p - pc[1] = 300.8 against 300.2,
    # so oil flows from cell 0 to cell 1 with the mobility of cell 0 (sw 0.2): 8 * 0.64 / 2.0 * 0.6 bar
    assert f1[1, 0] * 86400 == pytest.approx(8 * 0.64 / 2.0 * 0.6)


def test_well_blocks_and_duplicate_directions_are_left_out():
    x = [[300.0, 0.5], [290.0, 0.5], [250.0, 0.5]]
    model = FakeModel(x[:2], [8.0], [(0, 1)], 2, FakeContainer())
    cells, flux, _ = phase_fluxes(model, np.array([2000.0, 2000.0]))
    assert cells.shape == (1, 2) and flux.shape == (
        2,
        1,
    )  # one connection, though 5 are listed (2 + 2 + a well)


def test_connections_to_well_blocks_are_left_out_whichever_end_the_well_is():
    x = [[300.0, 0.5], [290.0, 0.5]]
    model = FakeModel(
        x, [8.0, 50.0], [(0, 1), (0, 2)], 2, FakeContainer()
    )  # block 2 is a well: (0, 2) has m < nres but p >= nres
    cells, flux, _ = phase_fluxes(model, np.array([2000.0, 2000.0]))
    assert cells.tolist() == [[0, 1]] and flux.shape == (2, 1)
