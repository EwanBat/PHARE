#!/usr/bin/env python3
"""
The mask layer of an inflow face eats an oblique Alfven wave that goes back to the face.

      face   mask layer
        │░░░░░░░░░░│                                          │ outflow
   wind ─►░░░░░░░░░│     ◄── packet, dB_y and dB_x ~ cos(k_y y)│
        │░░░░░░░░░░│                                          │
       x = 0      x = 11                                    x = 30      y periodic, L_y = 20

n = 1, B = (1, 0, 0), V = (0.5, 0, 0): the wind is slower than the Alfven speed (1), so the packet
reaches the face. dB = curl(A_z z), A_z = 0 beyond the packet, so div B = 0 and B_n is that of the
wind on the face. dV = dB: the packet goes toward -x.

Run twice, without and with the mask (curl mask on B, and the wind ions). Measured on mode k_y (the
noise of the particles is spread over the other modes), mean over the times the packet is in the layer:

    B_y in the layer     with / without the mask: the solver must mask (no pure-wind test sees it)
    shared nodes         the layer is cut by patch borders along x: B must be the same in both
                         patches (the potential is summed over the ranks), and div B
                         round-off (level 0)
    B_n on the face      without the mask the face keeps it at 1 exactly. The mask moves B_n
                         (curl of a potential), and E = -V x B on the face cannot bring it back

Usage:  mpirun -n 4 python3 inflow_mask_wave_2d.py [--mode 2] [--refine] [--no-ions] [--time 20]
"""

import argparse

import numpy as np

import pyphare.pharein as ph
from pyphare import cpp
from pyphare.simulator.simulator import Simulator, startMPI

from inflow_common import max_div_b

ph.NO_GUI()

V0, VTH, DL, CELLS = 0.5, 0.1, 0.5, (60, 40)
LAYER = 22  # cells: 3 patches along x
AMPLITUDE = 0.2  # largest dB_y
XC, WIDTH = 10.0, 7.0  # the packet is in x = 3 .. 17


def setup(args, masked):
    ky = 2 * np.pi * args.mode / (CELLS[1] * DL)
    a = AMPLITUDE * WIDTH / np.pi

    def inside(x):
        return np.abs(x - XC) < WIDTH

    def az(x, y):
        return a * (1 + np.cos(np.pi * (x - XC) / WIDTH)) * np.cos(ky * y) * inside(x)

    # the discrete curl of A_z on the level-0 grid: div B is zero to round-off there
    def dbx(x, y):
        return (az(x, y + DL / 2) - az(x, y - DL / 2)) / DL

    def dby(x, y):
        return -(az(x + DL / 2, y) - az(x - DL / 2, y)) / DL

    def const(c):
        return lambda x, y: c + 0.0 * x

    inflow = {
        "type": "super-magnetofast-hybrid-inflow",
        "velocity": [V0, 0.0, 0.0],
        "B": [1.0, 0.0, 0.0],
        "populations": {"protons": {"density": 1.0, "vth": [VTH] * 3}},
    }
    if masked:
        inflow["mask_layer"] = {"thickness": LAYER, "strength": args.strength, "ions": not args.no_ions}

    diag_dir = (
        f"phare_outputs/hybrid_inflow_mask_wave_m{args.mode}{'_amr' if args.refine else ''}"
        f"{'_noions' if args.no_ions else ''}_s{args.strength:g}_t{args.time:g}_{'mask' if masked else 'plain'}"
    )
    amr = {"refinement_boxes": {"L0": {"B0": [(0, 11), (24, 30)]}}} if args.refine else {}
    ph.global_vars.sim = None
    sim = ph.Simulation(
        smallest_patch_size=(10, 40),  # one row of patches along x: the ranks share the layer
        largest_patch_size=(10, 40),
        time_step=0.005,
        final_time=args.time,
        cells=CELLS,
        dl=(DL, DL),
        interp_order=1,
        hyper_resistivity=0.01,
        domain_boundaries={"xlower": inflow, "xupper": {"type": "outflow"}},
        diag_options={"format": "phareh5", "options": {"dir": diag_dir, "mode": "overwrite"}},
        **amr,
    )
    ph.MaxwellianFluidModel(
        bx=lambda x, y: 1.0 + dbx(x, y),
        by=dby,
        bz=const(0.0),
        protons={
            "charge": 1,
            "density": const(1.0),
            "vbulkx": lambda x, y: V0 + dbx(x, y),
            "vbulky": dby,
            "vbulkz": const(0.0),
            "vthx": const(VTH),
            "vthy": const(VTH),
            "vthz": const(VTH),
            "nbr_part_per_cell": 100,
            "init": {"seed": 5},
        },
    )
    ph.ElectronModel(closure="isothermal", Te=0.1)
    ph.ElectromagDiagnostics(quantity="B", write_timestamps=np.arange(0, args.time + 0.5, 1.0))
    return sim, diag_dir


def mode_amplitude(rows, mode):
    """amplitude of cos/sin(k_y y) along the last axis (the nodes of one period)"""
    n = rows.shape[-1]
    return 2 / n * np.abs(rows @ np.exp(-2j * np.pi * mode * np.arange(n) / n))


def level_b(hier, level):
    """Bx, By of a level (NaN where it has no patch) and the largest gap at nodes held by 2 patches"""
    n = np.array(CELLS) * 2**level
    fields = {"Bx": np.full(n + [1, 0], np.nan), "By": np.full(n + [0, 1], np.nan)}
    gap = 0.0
    for patch in hier.level(level).patches:
        for name, full in fields.items():
            data = patch.patch_datas[name]
            (gx, gy), (x0, y0) = data.ghosts_nbr[:2], patch.box.lower
            nx, ny = patch.box.shape + np.array([name == "Bx", name == "By"])
            new = np.asarray(data.dataset[:])[gx : gx + nx, gy : gy + ny]
            held = full[x0 : x0 + nx, y0 : y0 + ny]
            shared = ~np.isnan(held)
            if shared.any():
                gap = np.maximum(gap, np.max(np.abs(new - held)[shared]))
            held[...] = new
    return fields["Bx"], fields["By"], gap


def measure(diag_dir, args):
    """per time: amplitude of B_y in the layer, of B_n on the face, max |B_n - 1| (level 0), rms of
    B_y in the layer on the finest level, largest gap at shared nodes of all levels, largest |div B| on level 0"""
    from pyphare.pharesee.run import Run

    run = Run(diag_dir)
    out = []
    for t in np.arange(0, args.time + 0.5, 1.0):
        hier = run.GetB(t, all_primal=False)
        bx, by, gap = level_b(hier, 0)
        fine, divb = by[:LAYER], max_div_b(run, t)
        if args.refine:
            _, fine, gap1 = level_b(hier, 1)
            fine, gap = fine[: 2 * LAYER], np.maximum(gap, gap1)
        rms = np.sqrt(np.nanmean(fine**2))
        layer = np.sqrt(np.mean(mode_amplitude(by[:LAYER, :-1], args.mode) ** 2))
        out.append((t, layer, mode_amplitude(bx[0] - 1, args.mode), np.max(np.abs(bx[0] - 1)), rms, gap, divb))
    return np.array(out)


def check(plain, masked):
    print("\n    t    B_y layer: plain   mask     B_n face: plain   mask    max|B_n - 1| mask")
    for p, m in zip(plain[::3], masked[::3]):
        print(f"  {p[0]:5.1f}          {p[1]:.4f}  {m[1]:.4f}            {p[2]:.4f}  {m[2]:.4f}    {m[3]:.4f}")
    there = plain[:, 1] > 0.5 * np.max(plain[:, 1])  # the packet is in the layer
    ratio = np.mean(masked[there, 1]) / np.mean(plain[there, 1])
    fine = np.mean(masked[there, 4]) / np.mean(plain[there, 4])
    gap, divb = np.max(masked[:, 5]), np.max(masked[:, 6])  # np.max keeps a NaN
    bn = np.max(masked[:, 2])
    print(
        f"[measured] B_y in the layer, mask / plain: {ratio:.2f}, target <= {MAX_RATIO}\n"
        f"[measured] rms of B_y in the layer on the finest level, mask / plain: {fine:.2f}\n"
        f"[measured] mask: largest gap at shared nodes {gap:.1e}, max |div B| {divb:.3e}\n"
        f"[measured] B_n on the face: plain {np.max(plain[:, 3]):.1e} (max), mask {bn:.4f} "
        f"(mode, max over time) = {100 * bn / np.max(plain[:, 1]):.0f} % of the plain B_y"
    )
    assert np.max(plain[:, 3]) < 1e-10, "without a mask, B_n must stay that of the wind on the face"
    assert ratio <= MAX_RATIO, "the mask does not eat the wave in its layer"
    assert fine <= MAX_RATIO, "the mask does not eat the wave on the finest level"
    assert gap <= 1e-10, "two patches disagree on B at a shared node: is the potential summed?"
    assert divb <= 1e-10, "the mask makes div B"


MAX_RATIO = 0.85  # kaa, 2026-12-23: 0.59 (mode 1); 1.00 when the solver does not mask


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=int, default=1, help="periods along y")
    parser.add_argument("--refine", action="store_true", help="level 1 on a part of the layer")
    parser.add_argument("--no-ions", action="store_true", help="mask B only")
    parser.add_argument("--strength", type=float, default=0.01, help="1e-9: the test must fail")
    parser.add_argument("--time", type=float, default=20.0)
    args = parser.parse_args()

    results = []
    for masked in (False, True):
        sim, diag_dir = setup(args, masked)
        Simulator(sim).run().reset()
        if cpp.mpi_rank() == 0:
            results.append(measure(diag_dir, args))
    if cpp.mpi_rank() == 0:
        check(*results)


if __name__ == "__main__":
    startMPI()
    main()
