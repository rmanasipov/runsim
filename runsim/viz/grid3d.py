"""Three-dimensional views of a corner-point reservoir.

Layer maps flatten a reservoir to one slice. For a CO2 store that hides the
thing that matters most -- the plume is buoyant, so where it sits *vertically*
decides whether it reaches a producer. These build the real geometry instead.

The mesh comes from the ``.EGRID`` a finished run writes, so it is the grid the
simulator actually used, faults, pinch-outs, dropped cells and all -- not the
one the deck declared.

Rendering is off-screen by default, which is what lets a notebook keep the
images without an interactive window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["reservoir_mesh", "well_lines", "plot_reservoir", "RESERVOIR_VIEW"]

#: A camera that shows Norne's structure: across the long axis, tilted
#: enough to read the dip, with the vertical exaggerated so 600 m of column is
#: visible against 10 km of lateral extent.
#:
#: ``zoom`` is below 1 because wells are drawn with a riser above the reservoir
#: top, which makes the scene considerably taller than the rock alone.
RESERVOIR_VIEW = {"azimuth": 110.0, "elevation": 22.0, "zscale": 4.0, "zoom": 1.05}


def reservoir_mesh(egrid: str | Path, properties: dict[str, np.ndarray] | None = None) -> Any:
    """The active grid as a hexahedral mesh, with per-cell properties attached.

    Args:
        egrid: Path to an ``.EGRID``.
        properties: ``{name: values}``, one value per active cell -- porosity,
            permeability, a saturation read from a restart file.

    Returns:
        A ``pyvista.UnstructuredGrid``.

    Raises:
        ValueError: When a property has the wrong length. Silently attaching a
            mismatched array would colour the wrong cells.
    """
    import pyvista as pv  # noqa: PLC0415 -- optional, and slow to import
    from resdata.grid import Grid  # noqa: PLC0415

    grid = Grid(str(egrid))
    n = grid.get_num_active()

    corners = np.empty((n * 8, 3))
    for active in range(n):
        cell = grid.get_global_index(active_index=active)
        for corner in range(8):
            corners[active * 8 + corner] = grid.get_cell_corner(corner, global_index=cell)

    # Grid z is depth, positive downwards; pyvista renders +z upwards. Left as
    # it comes, the structure is drawn upside down -- the crest at the bottom of
    # the frame. That is wrong for any figure about a buoyant plume, so negate.
    corners[:, 2] *= -1.0

    connectivity = np.hstack([np.full((n, 1), 8), np.arange(n * 8).reshape(n, 8)]).ravel()
    mesh = pv.UnstructuredGrid(connectivity, np.full(n, pv.CellType.HEXAHEDRON), corners)

    for name, values in (properties or {}).items():
        values = np.asarray(values, dtype=float).ravel()
        if values.size != n:
            raise ValueError(
                f"{name!r} has {values.size:,} values for {n:,} active cells. "
                "Reservoir arrays must be per active cell, in active-index order."
            )
        mesh.cell_data[name] = values
    return mesh


def well_lines(
    egrid: str | Path,
    wells: dict[str, list[tuple[int, int, int]]],
    *,
    riser: float = 0.0,
) -> dict[str, Any]:
    """A polyline through each well's perforated cells.

    Args:
        egrid: Path to an ``.EGRID``.
        wells: ``{well: [(i, j, k), ...]}`` with 1-based indices, as decks use.
        riser: Metres to extend each well vertically above its shallowest
            perforation. Norne's CO2 injectors are completed over a handful of
            layers, so a trajectory drawn through the perforations alone is a
            stub tens of metres long inside an 8 km reservoir -- invisible, and
            worse, buried under the mesh where it cannot be labelled. A riser
            carries the line up out of the rock so the well reads as a stick
            and its label has somewhere to sit. It is a drawing aid: no part of
            it is completed, and ``0.0`` draws the perforations alone.

    Returns:
        ``{well: pyvista.PolyData}``, deepest point last so the line reads as a
        trajectory. Wells whose completions all fell in inactive cells are
        omitted.
    """
    import pyvista as pv  # noqa: PLC0415
    from resdata.grid import Grid  # noqa: PLC0415

    grid = Grid(str(egrid))
    lines: dict[str, Any] = {}
    for well, cells in wells.items():
        points = []
        for i, j, k in sorted(cells, key=lambda c: c[2]):
            try:
                x, y, z = grid.get_xyz(ijk=(i - 1, j - 1, k - 1))
            except (ValueError, IndexError):
                continue
            # Negated to match reservoir_mesh, so shallow is up.
            points.append((x, y, -z))
        if riser and points:
            # z is negated above, so the shallowest perforation is the largest.
            top = max(points, key=lambda pt: pt[2])
            points.insert(0, (top[0], top[1], top[2] + riser))
        if len(points) >= 2:
            lines[well] = pv.lines_from_points(np.asarray(points, dtype=float))
        elif points:
            lines[well] = pv.PolyData(np.asarray(points, dtype=float))
    return lines


def plot_reservoir(
    mesh: Any,
    scalars: str,
    *,
    wells: dict[str, Any] | None = None,
    injectors: list[str] | None = None,
    title: str | None = None,
    cmap: str = "viridis",
    log_scale: bool = False,
    clip: tuple[float, float] | None = None,
    screenshot: str | Path | None = None,
    window_size: tuple[int, int] = (1100, 800),
    view: dict[str, float] | None = None,
    opacity: float | None = None,
    well_radius: float = 90.0,
    well_labels: bool = True,
):
    """Render the reservoir coloured by one property, with wells drawn in.

    Args:
        mesh: From :func:`reservoir_mesh`.
        scalars: Which attached property to colour by.
        wells: From :func:`well_lines`.
        injectors: Which of them to draw in red; the rest are blue.
        title: Shown above the figure.
        cmap: Colour map.
        log_scale: For permeability, which spans orders of magnitude.
        clip: ``(low, high)`` percentiles to clip the colour range to, so a few
            extreme cells do not flatten everything else.
        opacity: Mesh transparency. Defaults to 0.18 when wells are drawn,
            because a solid mesh hides every trajectory inside it, and 1.0
            otherwise.
        well_radius: Tube radius in metres. The default is far wider than any
            real wellbore -- at 8 km across, a true-to-scale tube is under a
            pixel.
        well_labels: Name each well at the shallowest point of its trajectory.
        screenshot: Where to write the image.
        window_size: Pixels.
        view: Camera, defaulting to :data:`RESERVOIR_VIEW`.

    Returns:
        The rendered image as an array, so a notebook can display it inline.
    """
    import pyvista as pv  # noqa: PLC0415

    view = {**RESERVOIR_VIEW, **(view or {})}
    values = np.asarray(mesh.cell_data[scalars], dtype=float)
    limits = tuple(np.percentile(values[np.isfinite(values)], clip)) if clip else None

    # Vertical exaggeration is applied to the geometry rather than through
    # plotter.set_scale(), so that everything added to the scene -- mesh, wells,
    # label anchors -- lives in one coordinate system and a point computed from
    # the well geometry lands where the well is drawn.
    zscale = view["zscale"]
    mesh = mesh.scale([1.0, 1.0, zscale], inplace=False)

    plotter = pv.Plotter(off_screen=True, window_size=window_size)
    plotter.set_background("white")
    plotter.add_mesh(
        mesh,
        scalars=scalars,
        cmap=cmap,
        log_scale=log_scale,
        clim=limits,
        show_edges=False,
        opacity=(0.18 if wells else 1.0) if opacity is None else opacity,
        scalar_bar_args={"title": scalars, "color": "black", "n_labels": 5},
    )

    tops, names = [], []
    for name, line in (wells or {}).items():
        line = line.scale([1.0, 1.0, zscale], inplace=False)
        is_injector = injectors is not None and name in injectors
        # Tubes rather than lines: a line disappears against a coloured mesh.
        plotter.add_mesh(
            line.tube(radius=well_radius) if line.n_cells else line,
            color="#d62728" if is_injector else "#1f77b4",
        )
        # The shallowest point -- the top of the riser when there is one, which
        # is out of the rock and so not occluded by it.
        tops.append(line.points[int(np.argmax(line.points[:, 2]))])
        names.append(name)

    if tops and well_labels:
        plotter.add_point_labels(
            np.asarray(tops),
            names,
            font_size=11,
            text_color="black",
            shape="rounded_rect",
            shape_color="white",
            shape_opacity=0.75,
            show_points=False,
            always_visible=True,
        )

    plotter.view_isometric()
    plotter.camera.azimuth = view["azimuth"]
    plotter.camera.elevation = view["elevation"]
    # Exaggeration and risers both move the bounds, so refit before zooming or
    # the model sits small in a mostly empty frame -- or runs out of it.
    plotter.reset_camera()
    plotter.camera.zoom(view.get("zoom", 1.4))
    if title:
        plotter.add_text(title, font_size=12, color="black")
    return plotter.show(screenshot=str(screenshot) if screenshot else True, return_img=True)
