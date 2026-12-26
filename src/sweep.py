"""
Sweep electronic damage and positional disorder against photon dose and
compare the diffraction patterns with the joint-histogram metrics in
hist2d.py.

For each photon dose and noise seed the script simulates:

    control    the undamaged crystal, with an independent noise draw
    control2   a second independent noise draw of the undamaged crystal;
               the L1 distance of this from the control is the
               sampling-noise null for the histogram distance
    elec:*     electronic damage (electron occupancies from ELECTRONIC_CASES)
    disorder:* random positional jitter of each atom (sigma in Angstrom)
    strain:uniform-*   lattice constants stretched by (1 + e), molecule intact
    strain:gradient-*  strain growing linearly from 0 at the centre to e at
                       the crystal edge (peak broadening, not just a shift)

and compares each with the noisy ideal pattern. Rows go to a CSV file and a
summary (mean +/- std over seeds) is printed.

Run from anywhere:

    python src/sweep.py --seeds 5 --output sweep_results.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

SIM_DIR = Path(__file__).resolve().parent / "simulations"
sys.path.insert(0, str(SIM_DIR))

import hist2d  # noqa: E402
from build_nanocrystal import crystal_from_pdb_2d  # noqa: E402
from nanocrystal_sim import simulate_diffraction  # noqa: E402

# Electronic damage: {Z: (p1s, p2, p3)} overrides of the neutral occupancies
ELECTRONIC_CASES = {
    "elec:C-1s-ionised": {6: (1, 4, 0)},
    "elec:all-1s-ionised": {
        6: (1, 4, 0),
        7: (1, 5, 0),
        8: (1, 6, 0),
        16: (1, 8, 6),
    },
}

METRICS = [
    "intensity_ratio",
    "logratio_mean",
    "logratio_std",
    "bragg_fraction",
    "wilson_dslope",
    "ratio_lowq",
    "ratio_highq",
    "hist_l1_vs_control",
    "mutual_info",
    "mi_fraction",
    "regression_slope",
    "marginal_ks",
    "logratio_dim",
    "logratio_bright",
]


def jittered(crystal, sigma, rng):
    """Copy of the crystal with each atom displaced by N(0, sigma) in x, y."""
    out = crystal.copy()
    out[:, :2] += rng.normal(0.0, sigma, (len(crystal), 2))
    return out


def gradient_strained(crystal, eps):
    """Strain growing linearly from 0 at the centre to eps at the edge.

    Each coordinate is displaced by eps * x * |x| / half-width, so the local
    strain is 2 * eps * |x| / half-width at most. This applies to the atoms
    directly, so molecules are very slightly deformed too.
    """
    out = crystal.copy()
    for ax in (0, 1):
        half = np.abs(out[:, ax]).max()
        out[:, ax] += eps * out[:, ax] * np.abs(out[:, ax]) / half
    return out


def grid_extent(crystal, margin):
    """Fixed (lo, span) box around the crystal with a fractional margin."""
    xy = crystal[:, :2]
    lo, span = xy.min(axis=0), xy.max(axis=0) - xy.min(axis=0)
    return lo - margin * span, span * (1 + 2 * margin)


def add_noise(pattern, scale, rng):
    """Poisson counts for a pattern at the given photons-per-intensity scale.

    scale=None leaves the pattern noise-free.
    """
    if scale is None:
        return pattern
    return rng.poisson(pattern * scale).astype(float)


def normalised_hist(ideal, obs, edges, floor):
    """Joint histogram of log(ideal) against log(obs), normalised to sum 1."""
    H, _, _ = np.histogram2d(
        np.log(ideal.ravel() + floor), np.log(obs.ravel() + floor), bins=[edges, edges]
    )
    return H / H.sum()


def run_sweep(
    make_crystal,
    ngrid,
    photons,
    seeds,
    jitters,
    strains=(),
    margin=0.05,
    shells=30,
    hist_bins=40,
):
    """Run every case at every dose and seed; return a list of row dicts.

    make_crystal(scale) must return the crystal with its lattice constants
    multiplied by `scale`. Every case is simulated on the same fixed grid
    (the ideal crystal's box plus `margin`), otherwise strain would be
    absorbed by the grid and the pattern would not change.
    """
    crystal = make_crystal(1.0)
    extent = grid_extent(crystal, margin)

    def sim(c, occupancy=None):
        return simulate_diffraction(c, 2, ngrid, occupancy=occupancy, extent=extent)

    ideal, _, radial_q = sim(crystal)
    deterministic = {
        name: sim(crystal, occ)[0] for name, occ in ELECTRONIC_CASES.items()
    }
    for eps in strains:
        deterministic[f"strain:uniform-{eps:g}"] = sim(make_crystal(1 + eps))[0]
        deterministic[f"strain:gradient-{eps:g}"] = sim(
            gradient_strained(crystal, eps)
        )[0]

    rows = []
    for seed in range(seeds):
        rng = np.random.default_rng(seed)
        clean = {"control": ideal, "control2": ideal, **deterministic}
        for sigma in jitters:
            clean[f"disorder:jitter-{sigma:g}A"] = sim(jittered(crystal, sigma, rng))[0]

        for dose in photons:
            scale = None if dose <= 0 else dose / ideal.mean()
            floor = 1e-12 if scale is None else 1.0
            ideal_n = add_noise(ideal, scale, rng)
            obs = {name: add_noise(p, scale, rng) for name, p in clean.items()}

            all_logs = [np.log(a + floor) for a in [ideal_n, *obs.values()]]
            edges = np.linspace(
                min(a.min() for a in all_logs),
                max(a.max() for a in all_logs),
                hist_bins + 1,
            )
            H_control = normalised_hist(ideal_n, obs["control"], edges, floor)
            _, _, slope_ref, _ = hist2d.wilson_fit(ideal_n, radial_q, shells)

            for name, o in obs.items():
                lr_mean, lr_std = hist2d.log_ratio_stats(ideal_n, o, floor)
                _, ratio = hist2d.shell_ratio(ideal_n, o, radial_q, shells)
                _, _, slope, _ = hist2d.wilson_fit(o, radial_q, shells)
                # control2 is compared with control: the noise-only null
                H = normalised_hist(ideal_n, o, edges, floor)
                l1 = np.abs(H - H_control).sum() if name != "control" else 0.0
                # H is normalised to sum 1; MI only needs the proportions
                mi, h_ideal = hist2d.mutual_information(H)
                lr_dim, lr_bright = hist2d.dim_bright_log_ratio(ideal_n, o, floor)
                rows.append(
                    {
                        "photons_per_pixel": dose,
                        "seed": seed,
                        "case": name,
                        "intensity_ratio": o.sum() / ideal_n.sum(),
                        "logratio_mean": lr_mean,
                        "logratio_std": lr_std,
                        "bragg_fraction": hist2d.bragg_fraction(o),
                        "wilson_dslope": slope - slope_ref,
                        "ratio_lowq": np.nanmean(ratio[:5]),
                        "ratio_highq": np.nanmean(ratio[-5:]),
                        "hist_l1_vs_control": l1,
                        "mutual_info": mi,
                        "mi_fraction": mi / h_ideal,
                        "regression_slope": hist2d.regression_slope(ideal_n, o, floor),
                        "marginal_ks": hist2d.marginal_ks(ideal_n, o),
                        "logratio_dim": lr_dim,
                        "logratio_bright": lr_bright,
                    }
                )
    return rows


def summarise(rows):
    """Mean and std over seeds for each (dose, case) and metric."""
    keys = []
    for r in rows:
        k = (r["photons_per_pixel"], r["case"])
        if k not in keys:
            keys.append(k)
    out = []
    for dose, case in keys:
        sel = [r for r in rows if r["photons_per_pixel"] == dose and r["case"] == case]
        entry = {"photons_per_pixel": dose, "case": case, "n_seeds": len(sel)}
        for m in METRICS:
            vals = np.array([r[m] for r in sel])
            entry[m] = (vals.mean(), vals.std())
        out.append(entry)
    return out


def print_summary(summary):
    # the CSV holds every metric; the printed table shows the main ones
    cols = [
        ("I ratio", "intensity_ratio"),
        ("lr dim", "logratio_dim"),
        ("lr bright", "logratio_bright"),
        ("bragg", "bragg_fraction"),
        ("slope", "regression_slope"),
        ("KS marg", "marginal_ks"),
        ("L1/ctrl", "hist_l1_vs_control"),
        ("MI frac", "mi_fraction"),
    ]
    dose_prev = None
    for e in summary:
        if e["photons_per_pixel"] != dose_prev:
            dose = e["photons_per_pixel"]
            label = "noise-free" if dose <= 0 else f"{dose:g} photons/pixel"
            print(f"\n=== {label}  (mean +/- std over {e['n_seeds']} seeds) ===")
            print(f"{'case':26s}" + "".join(f"{c[0]:>14s}" for c in cols))
            dose_prev = dose
        cells = "".join(f"{e[m][0]:.3f}+/-{e[m][1]:.2f}".rjust(14) for _, m in cols)
        print(f"{e['case']:26s}{cells}")
    print(
        "\nL1/ctrl: histogram distance from the control; the 'control2' row is "
        "the noise-only null, so a case is only distinguishable when its L1 is "
        "clearly above it."
    )


def write_csv(rows, path):
    fields = ["photons_per_pixel", "seed", "case", *METRICS]
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--pdbname", type=Path, default=SIM_DIR / "1JA6.pdb")
    p.add_argument("--ncell", type=int, default=4, help="Unit cells per axis")
    p.add_argument("--a", type=float, default=39.0, help="Lattice constant a (A)")
    p.add_argument("--b", type=float, default=39.0, help="Lattice constant b (A)")
    p.add_argument("--gridsize", type=int, default=256, help="Pixels per axis")
    p.add_argument(
        "--photons",
        type=float,
        nargs="+",
        default=[0, 1000, 100, 10],
        help="Mean photons/pixel of the ideal pattern; 0 means noise-free",
    )
    p.add_argument(
        "--jitter",
        type=float,
        nargs="+",
        default=[0.5, 1.0],
        help="Positional disorder sigmas (Angstrom)",
    )
    p.add_argument(
        "--strain",
        type=float,
        nargs="+",
        default=[0.005, 0.01],
        help="Strain magnitudes, applied as both uniform and gradient strain",
    )
    p.add_argument(
        "--margin",
        type=float,
        default=0.05,
        help="Fractional margin around the crystal for the fixed real-space grid",
    )
    p.add_argument("--seeds", type=int, default=5, help="Noise/jitter realisations")
    p.add_argument("--shells", type=int, default=30, help="Number of q shells")
    p.add_argument("--output", type=Path, default=Path("sweep_results.csv"))
    args = p.parse_args()

    def make_crystal(scale):
        return crystal_from_pdb_2d(
            args.pdbname, ncell=args.ncell, a=args.a * scale, b=args.b * scale
        )

    rows = run_sweep(
        make_crystal,
        args.gridsize,
        args.photons,
        args.seeds,
        args.jitter,
        strains=args.strain,
        margin=args.margin,
        shells=args.shells,
    )
    write_csv(rows, args.output)
    print_summary(summarise(rows))
    print(f"\nWrote {len(rows)} rows to {args.output}")


if __name__ == "__main__":
    main()
