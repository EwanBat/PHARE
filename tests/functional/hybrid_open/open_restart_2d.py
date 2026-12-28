#!/usr/bin/env python3
"""
Hybrid open faces: a restart gives the same run. 2D, MPI.

    run 0:   t = 0 ──────────── T/2 ──────────── T        restart files written at T/2
    run 1:                      T/2 ──────────── T        started from them

Both x faces are open with the flux counter. An open face keeps between steps the history of its
inside band and the remainders of its counters: without them the restarted run lets in other
particles (differences of 1e-1 in the fields). A density bump that drifts to x-upper makes the
history change with y and t.

At T both runs must be equal to round-off (fields 1e-12, particles 1e-10), on every level: a
restart stores the particles in another order, so the deposits are summed in another order.

--refine: a level 1 that touches both open faces.

Usage:  mpirun -n 4 python3 open_restart_2d.py [--refine]
"""

import sys

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.simulator.simulator import Simulator, startMPI

ph.NO_GUI()

V0 = 0.5
VTH = 0.3
TIME_STEP = 0.005
N_STEPS = 80
T_RESTART = TIME_STEP * N_STEPS / 2
T_END = TIME_STEP * N_STEPS
OUT = "phare_outputs/hybrid_open_restart_2d"
CELLS, DL = (40, 32), (0.2, 0.2)

FIELD_TOLERANCE = 1e-12
PARTICLE_TOLERANCE = 1e-10


def simulation(diag_dir, restart_options, refine):
    ph.global_vars.sim = None
    face = {"type": "open", "flux_counter": True, "inward_stream_limit": False}
    level1 = {"refinement_boxes": {"L0": {"B0": [(0, 10), (CELLS[0] - 1, 21)]}}}
    sim = ph.Simulation(
        smallest_patch_size=10,
        largest_patch_size=20,
        time_step=TIME_STEP,
        time_step_nbr=N_STEPS,
        cells=CELLS,
        dl=DL,
        interp_order=1,
        resistivity=0.001,
        hyper_resistivity=0.001,
        domain_boundaries={"xlower": dict(face), "xupper": dict(face)},
        diag_options={"format": "phareh5", "options": {"dir": diag_dir, "mode": "overwrite"}},
        restart_options=restart_options,
        **(level1 if refine else {}),
    )

    def const(c):
        return lambda x, y: c + 0.0 * x

    def density(x, y):
        lx, ly = (n * d for n, d in zip(CELLS, DL))
        bump = np.exp(-(((x - 0.75 * lx) / 1.0) ** 2))
        return 1.0 + 0.4 * bump * (1.0 + 0.5 * np.cos(2 * np.pi * y / ly))

    ph.MaxwellianFluidModel(
        bx=const(1.0),
        by=const(0.3),
        bz=const(0.0),
        protons={
            "charge": 1,
            "density": density,
            "vbulkx": const(V0),
            "vbulky": const(0.0),
            "vbulkz": const(0.0),
            "vthx": const(VTH),
            "vthy": const(VTH),
            "vthz": const(VTH),
            "nbr_part_per_cell": 50,
            "init": {"seed": 2468},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.1)

    timestamps = np.array([T_END])
    for quantity in ["E", "B"]:
        ph.ElectromagDiagnostics(quantity=quantity, write_timestamps=timestamps)
    for quantity in ["charge_density", "bulkVelocity"]:
        ph.FluidDiagnostics(quantity=quantity, write_timestamps=timestamps)
    ph.ParticleDiagnostics(quantity="domain", population_name="protons", write_timestamps=timestamps)
    return sim


def sorted_particles(particles):
    """one row per particle (cell, delta, v, weight), rows sorted"""
    rows = np.column_stack(
        [particles.iCells, particles.deltas, particles.v, particles.weights]
    ).astype(float)
    return rows[np.lexsort(rows.T[::-1])]


def compare(dir0, dir1, levels):
    from pyphare.pharesee.hierarchy.fromh5 import get_all_available_quantities_from_h5
    from pyphare.pharesee.hierarchy.patchdata import ParticleData

    h0 = get_all_available_quantities_from_h5(dir0, T_END)
    h1 = get_all_available_quantities_from_h5(dir1, T_END)
    assert set(h0.quantities()) == set(h1.quantities())

    compared, failures = 0, []
    worst_field = worst_particle = 0.0
    for level in range(levels):
        patches0, patches1 = h0.level(level).patches, h1.level(level).patches
        assert patches0 and len(patches0) == len(patches1)
        for p0, p1 in zip(patches0, patches1):
            assert p0.box == p1.box, f"patches differ: {p0.box} {p1.box}"
            for key, pd0 in p0.patch_datas.items():
                where = f"level {level} {key} {p0.box}"
                compared += 1
                is_particles = isinstance(pd0, ParticleData)
                read = sorted_particles if is_particles else (lambda data: np.asarray(data[:]))
                a, b = read(pd0.dataset), read(p1.patch_datas[key].dataset)
                if a.shape != b.shape:
                    failures.append(f"{where}: shapes {a.shape} against {b.shape}")
                    continue
                if not np.array_equal(np.isnan(a), np.isnan(b)):
                    failures.append(f"{where}: not NaN at the same places")
                    continue
                diff = float(np.nanmax(np.abs(a - b), initial=0.0))
                if is_particles:
                    worst_particle = max(worst_particle, diff)
                else:
                    worst_field = max(worst_field, diff)
                if diff > (PARTICLE_TOLERANCE if is_particles else FIELD_TOLERANCE):
                    failures.append(f"{where}: max difference {diff}")
    print(
        f"[measured] restart (open x faces, {levels} level(s)): {compared} patch datas at "
        f"t = {T_END}, max difference fields {worst_field:.2e} (<= {FIELD_TOLERANCE}), "
        f"particles {worst_particle:.2e} (<= {PARTICLE_TOLERANCE})"
    )
    assert not failures, "the restarted run differs:\n" + "\n".join(failures)


def main():
    refine = "--refine" in sys.argv[1:]
    out = OUT + ("_refine" if refine else "")
    dir0, dir1, restart_dir = f"{out}/run0", f"{out}/run1", f"{out}/restarts"

    sim = simulation(
        dir0, dict(dir=restart_dir, mode="overwrite", timestamps=[T_RESTART]), refine
    )
    Simulator(sim).run().reset()

    sim = simulation(
        dir1, dict(dir=restart_dir, mode="overwrite", restart_time=T_RESTART), refine
    )
    Simulator(sim).run().reset()

    if cpp.mpi_rank() == 0:
        compare(dir0, dir1, levels=2 if refine else 1)


if __name__ == "__main__":
    startMPI()
    main()
