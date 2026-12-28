#!/usr/bin/env python3
"""
A super-fast wind in the external field of a dipole that stands downstream, out of the box.

No planet, no shock: the total field has to become the wind's alone, for the wind carries away the
dipole's field and brings its own. The inflow face, and the mask target if there is a mask, hold

    B1 = B_wind - B0

The face keeps its initial normal field, so the run starts with the dipole and its mirror image
in the face, whose normal fields cancel there:

    B1(t=0) = B_wind + B_mirror

Two wrong fields are looked for in the Bx of the total field, upstream of the edges of the box:

    the dipole's own Bx on the face, frozen in the wind      coefficient 1 if the start does not match
    V t d(B0y)/dy, which a face B1 = B_wind would make grow  coefficient 1 if the face holds the sum

The coefficients are a least-squares fit of Bx by the two patterns: the particle noise averages out.
"""

import argparse
from pathlib import Path

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.pharesee.run import Run
from pyphare.simulator.simulator import Simulator, startMPI

ph.NO_GUI()

cells, dl = (80, 240), (0.5, 0.5)
time_step, final_time = 0.01, 40.0  # 5 crossings of the box
# the default, 1e-4, lets waves of 2 to 4 cells grow near the outflow faces along y until the run
# dies (t = 27 to 34)
hyper_resistivity = 0.01
V = 5.0
B_wind = np.array([0.0, 0.6, 0.8])
vth, Te = 0.3, 0.1
distance = 77.0  # of the dipole to the inflow face
field_on_face = 0.24  # of the dipole, at its own height
y_dipole = 0.5 * cells[1] * dl[1]
moment = (0.0, -2.0 * np.pi * field_on_face * distance**2)
edge = 20.0  # the wind is disturbed near the outflow faces along y: it is not measured there
times = np.arange(0.0, final_time + 1e-6, 2.0)


def potential(x_dipole):
    """A_z of ph.DipoleExternalField in 2D, for this moment."""

    def a0z(x, y):
        X, Y = x - x_dipole, y - y_dipole
        return -moment[1] * X / (2.0 * np.pi * (X**2 + Y**2))

    return a0z


def curl(a0z):
    """The solver's own curl on level 0: div B is round-off."""
    dx, dy = dl
    return (
        lambda x, y: (a0z(x, y + dy / 2) - a0z(x, y - dy / 2)) / dy,
        lambda x, y: -(a0z(x + dx / 2, y) - a0z(x - dx / 2, y)) / dx,
        lambda x, y: 0.0 * x,
    )


B0 = curl(potential(distance))
B_mirror = curl(potential(-distance))


def plus_wind(field, sign):
    def component(wind, b):
        return lambda x, y: wind + sign * b(x, y)

    return tuple(component(wind, b) for wind, b in zip(B_wind, field))


def uniform(value):
    return lambda x, y: value + 0.0 * x


def run(diag_dir, mask_layer):
    masked = {} if mask_layer is None else {"mask_layer": mask_layer}
    sim = ph.Simulation(
        time_step=time_step,
        final_time=final_time,
        cells=cells,
        dl=dl,
        hyper_resistivity=hyper_resistivity,
        refinement_boxes={},
        domain_boundaries={
            "xlower": {
                "type": "super-magnetofast-hybrid-inflow",
                "B": plus_wind(B0, -1.0),
                "velocity": (V, 0.0, 0.0),
                "populations": {"protons": {"density": 1.0, "vth": (vth,) * 3}},
                **masked,
            },
            **{side: {"type": "outflow"} for side in ("xupper", "ylower", "yupper")},
        },
        diag_options={
            "format": "phareh5",
            "options": {"dir": diag_dir, "mode": "overwrite"},
        },
    )
    ph.DipoleExternalField(position=(distance, y_dipole), moment=moment, radius=0.0)
    ph.MaxwellianFluidModel(
        **dict(zip(("bx", "by", "bz"), plus_wind(B_mirror, 1.0))),
        protons={
            "charge": 1,
            "density": uniform(1.0),
            "vbulkx": uniform(V),
            "vbulky": uniform(0.0),
            "vbulkz": uniform(0.0),
            **{f"vth{c}": uniform(vth) for c in "xyz"},
            "nbr_part_per_cell": 50,
            "init": {"seed": 1234},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=Te)
    for quantity in ("B", "B1"):
        ph.ElectromagDiagnostics(quantity=quantity, write_timestamps=times)
    for quantity in ("charge_density", "bulkVelocity"):
        ph.FluidDiagnostics(quantity=quantity, write_timestamps=times)
    Simulator(sim).run().reset()


def total_B(run_, time):
    """{component: (x, y, values)} of the domain nodes, one row per node and patch."""
    found = {c: [] for c in "xyz"}
    for patch in run_.GetB(time, all_primal=False).level(0, time).patches:
        for c in "xyz":
            pd = patch.patch_datas[f"B{c}"]
            inside = tuple(slice(g, -g) for g in pd.ghosts_nbr)
            x, y = np.meshgrid(pd.x[inside[0]], pd.y[inside[1]], indexing="ij")
            values = pd.dataset[:][inside]
            found[c].append(np.stack([x.ravel(), y.ravel(), values.ravel()]))
    return {c: np.concatenate(parts, axis=1) for c, parts in found.items()}


def errors(run_, time):
    B = total_B(run_, time)

    def away_from_edges(x, y, values):
        keep = np.abs(y - y_dipole) < 0.5 * cells[1] * dl[1] - edge
        return x[keep], y[keep], values[keep]

    x, y, Bx = away_from_edges(*B["x"])
    frozen = B0[0](0.0 * x, y)
    slope = (B0[1](0.0 * x, y + 1e-3) - B0[1](0.0 * x, y - 1e-3)) / 2e-3
    growing = np.maximum(V * time - x, 0.0) * slope

    patterns = [frozen, growing] if np.any(growing) else [frozen]
    fit = np.linalg.lstsq(np.stack(patterns, axis=1), Bx, rcond=None)[0]

    _, _, By = away_from_edges(*B["y"])
    return {
        "frozen": fit[0],
        "growing": fit[1] if len(fit) > 1 else 0.0,
        "rms_Bx": np.sqrt(np.mean(Bx**2)),
        "mean_dBy": np.mean(By) - B_wind[1],
        "largest_growing": np.max(np.abs(growing)),
    }


def check(diag_dir):
    run_ = Run(diag_dir)
    print("time  frozen  growing  rms Bx  mean By - wind  (sum would give |Bx| up to)")
    for time in times:
        e = errors(run_, time)
        print(
            f"{time:4.0f}  {e['frozen']:+.3f}  {e['growing']:+.4f}  {e['rms_Bx']:.4f}  "
            f"{e['mean_dBy']:+.4f}  {e['largest_growing']:.2f}"
        )
    assert abs(e["frozen"]) < 0.2, "the dipole's normal field is frozen in the wind"
    assert abs(e["growing"]) < 0.05, "Bx grows on the inflow face"
    assert abs(e["mean_dBy"]) < 0.1 * field_on_face, "the wind carries the dipole's By"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask", action="store_true")
    mask = parser.parse_args().mask
    diag_dir = str(
        Path("phare_outputs/hybrid_external_field") / f"dipole_wind_mask_{mask}"
    )
    startMPI()
    run(diag_dir, {"thickness": 20, "strength": 0.01} if mask else None)
    if cpp.mpi_rank() == 0:
        check(diag_dir)
