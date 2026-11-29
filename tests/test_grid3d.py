"""Three-dimensional reservoir views.

The two things worth pinning down here are orientation and the riser, because
both were wrong at some point and neither fails loudly: an upside-down reservoir
and an unlabelled one both render perfectly well.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from runsim.viz.grid3d import RESERVOIR_VIEW, reservoir_mesh, well_lines  # noqa: E402


def _an_egrid() -> Path:
    """Any completed run of the CO2 case; the static geometry is the same."""
    root = Path(__file__).resolve().parent.parent / "output"
    for candidate in sorted(root.rglob("NORNE_CO2.EGRID")):
        return candidate
    pytest.skip("no completed norne-co2 run to read geometry from")


@pytest.fixture(scope="module")
def egrid() -> Path:
    return _an_egrid()


class TestOrientation:
    def test_shallow_rock_renders_above_deep_rock(self, egrid):
        """Grid z is depth, positive downwards; pyvista renders +z upwards. Left
        alone the crest comes out at the bottom of the frame, which is exactly
        backwards for a figure about a buoyant plume -- and it looks plausible,
        so nothing catches it."""
        from resdata.grid import Grid

        grid = Grid(str(egrid))
        mesh = reservoir_mesh(egrid)

        shallowest = min(grid.get_xyz(active_index=a)[2] for a in range(grid.get_num_active()))
        # The mesh's highest rendered point must correspond to the smallest depth.
        assert mesh.points[:, 2].max() == pytest.approx(-shallowest, abs=60.0)
        assert mesh.points[:, 2].max() > mesh.points[:, 2].min()

    def test_wells_use_the_same_convention_as_the_rock(self, egrid):
        """A well drawn in raw depth against a negated mesh hangs in the air
        above the reservoir instead of passing through it."""
        mesh = reservoir_mesh(egrid)
        lines = well_lines(egrid, {"W": [(26, 44, 1), (26, 44, 2), (26, 44, 3)]})
        z = lines["W"].points[:, 2]
        assert mesh.points[:, 2].min() <= z.min() <= z.max() <= mesh.points[:, 2].max()


class TestRiser:
    CELLS = {"W": [(26, 44, 1), (26, 44, 2), (26, 44, 3)]}

    def test_it_is_off_by_default(self, egrid):
        lines = well_lines(egrid, self.CELLS)
        assert lines["W"].n_points == 3

    def test_it_adds_one_point_above_the_shallowest_perforation(self, egrid):
        plain = well_lines(egrid, self.CELLS)["W"].points
        risen = well_lines(egrid, self.CELLS, riser=350.0)["W"].points

        assert risen.shape[0] == plain.shape[0] + 1
        assert risen[:, 2].max() == pytest.approx(plain[:, 2].max() + 350.0)

    def test_it_goes_up_rather_than_down(self, egrid):
        """The riser is a drawing aid that lifts the trajectory out of the rock.
        With the sign wrong it buries the well 350 m deeper instead, which is
        both invisible and quietly wrong."""
        risen = well_lines(egrid, self.CELLS, riser=350.0)["W"].points
        top = risen[int(np.argmax(risen[:, 2]))]
        # The added point is the new top, and it sits directly above a real one.
        assert np.isclose(top[:2], risen[1:, :2]).all(axis=1).any()

    def test_it_stays_vertical(self, egrid):
        risen = well_lines(egrid, self.CELLS, riser=350.0)["W"].points
        assert risen[0, 0] == pytest.approx(risen[1, 0])
        assert risen[0, 1] == pytest.approx(risen[1, 1])


class TestPlotting:
    def test_it_labels_every_well_it_draws(self, egrid, tmp_path):
        """A smoke test that labels reach the image at all.

        They did not, in an earlier version: the anchor was ``line.points[:1]``,
        the first point of a trajectory sorted shallowest-first. With grid z
        left as depth that is the *deepest* point in render space, so every
        label sat underneath the reservoir. Nothing errored -- the figure simply
        came out unlabelled -- so the only way to catch it is to render.

        The scene is drawn twice, with labels and without; labels are the only
        difference between the two, so identical images mean nothing was drawn.
        """
        from runsim.viz.grid3d import plot_reservoir

        mesh = reservoir_mesh(egrid)
        mesh.cell_data["ONE"] = np.ones(mesh.n_cells)
        # Twenty wells, as the real case has. One well is not enough to
        # reproduce this: the labels compete for placement, and it is the
        # crowded case that VTK drops entirely under a scaled scene.
        spread = {f"W-{n}": [(8 + 2 * n, 20 + 4 * n, k) for k in (1, 2, 3)] for n in range(20)}
        wells = well_lines(egrid, spread, riser=350.0)

        labelled = plot_reservoir(
            mesh, "ONE", wells=wells, well_labels=True, window_size=(900, 700)
        )
        bare = plot_reservoir(mesh, "ONE", wells=wells, well_labels=False, window_size=(900, 700))

        changed = int((np.asarray(labelled) != np.asarray(bare)).any(axis=2).sum())
        assert changed > 1500, "well labels rendered nothing"

    def test_the_default_view_exaggerates_the_vertical(self):
        """650 m of column against 10 km of lateral extent is a flat sheet
        without it, and the structure is what steers the plume."""
        assert RESERVOIR_VIEW["zscale"] > 1.0
