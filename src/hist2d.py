import argparse

import numpy as np
import matplotlib.pyplot as plt


def joint_hist(I_ideal, I_obs, bins=200):
    """2D joint histogram of log(I_ideal) against log(I_obs)."""
    x = np.log(np.asarray(I_ideal).flatten() + 1e-12)
    y = np.log(np.asarray(I_obs).flatten() + 1e-12)
    return np.histogram2d(x, y, bins=bins)


def centred_radial_q(shape, dq):
    """|q| for each pixel of an fftshifted pattern, zero at the centre.

    Args:
        shape: (ny, nx) of the pattern.
        dq: pixel size in q, in the same units the pattern was simulated
            with (1/Angstrom, no 2*pi, i.e. q = 1/d).
    """
    ny, nx = shape
    qy = (np.arange(ny) - ny // 2) * dq
    qx = (np.arange(nx) - nx // 2) * dq
    qx, qy = np.meshgrid(qx, qy)
    return np.hypot(qx, qy)


def shell_edges(radial_q, nshells):
    """Shell edges from q=0 to the largest complete circle on the detector.

    Stopping at the inscribed circle avoids partly filled shells in the
    corners of a square pattern.
    """
    ny, nx = radial_q.shape
    qmax = radial_q[ny // 2, 0] if ny <= nx else radial_q[0, nx // 2]
    return np.linspace(0.0, qmax, nshells + 1)


def shell_sums(values, radial_q, edges):
    """Sum and pixel count of `values` in each q shell."""
    idx = np.digitize(radial_q.ravel(), edges) - 1
    valid = (idx >= 0) & (idx < len(edges) - 1)
    sums = np.bincount(
        idx[valid], weights=np.asarray(values).ravel()[valid], minlength=len(edges) - 1
    )
    counts = np.bincount(idx[valid], minlength=len(edges) - 1)
    return sums, counts


def shell_ratio(I_ideal, I_obs, radial_q, nshells=30):
    """Per-shell ratio sum(I_obs) / sum(I_ideal).

    Electronic damage shows up as a smooth, q-dependent departure from 1.

    Returns:
        q_centres, ratio (NaN where a shell has no intensity)
    """
    edges = shell_edges(radial_q, nshells)
    s_ideal, _ = shell_sums(I_ideal, radial_q, edges)
    s_obs, _ = shell_sums(I_obs, radial_q, edges)
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(s_ideal > 0, s_obs / s_ideal, np.nan)
    return 0.5 * (edges[:-1] + edges[1:]), ratio


def wilson_fit(intensity, radial_q, nshells=30):
    """Wilson plot: ln(mean I per shell) against q^2, with a linear fit.

    If q = 1/d then I ~ exp(-2 B s^2) with s = q/2, so slope = -B/2 and
    B = -2 * slope. Positional disorder gives a steeper (more negative)
    slope than electronic damage, which has no q^2 dependence of that form.

    Returns:
        q2, ln_mean_I, slope, intercept (shells with no intensity dropped)
    """
    edges = shell_edges(radial_q, nshells)
    sums, counts = shell_sums(intensity, radial_q, edges)
    centres = 0.5 * (edges[:-1] + edges[1:])
    ok = (counts > 0) & (sums > 0)
    q2 = centres[ok] ** 2
    ln_i = np.log(sums[ok] / counts[ok])
    slope, intercept = np.polyfit(q2, ln_i, 1)
    return q2, ln_i, slope, intercept


def main():
    p = argparse.ArgumentParser(description="Compare ideal and observed patterns")
    p.add_argument("--ideal", default="ideal.npy", help="Ideal intensity .npy")
    p.add_argument("--observed", default="observed.npy", help="Observed .npy")
    p.add_argument(
        "--dq",
        type=float,
        default=1.0,
        help="Pixel size in q (1/Angstrom, q=1/d). Must match the simulation.",
    )
    p.add_argument("--shells", type=int, default=30, help="Number of q shells")
    args = p.parse_args()

    I_ideal = np.load(args.ideal)
    I_obs = np.load(args.observed)

    H, xedges, yedges = joint_hist(I_ideal, I_obs)

    radial_q = centred_radial_q(I_ideal.shape, args.dq)
    q_c, ratio = shell_ratio(I_ideal, I_obs, radial_q, args.shells)
    q2_i, ln_i, slope_i, _ = wilson_fit(I_ideal, radial_q, args.shells)
    q2_o, ln_o, slope_o, _ = wilson_fit(I_obs, radial_q, args.shells)

    print(f"Wilson slope ideal:    {slope_i:.4g}  (B = {-2 * slope_i:.4g} A^2)")
    print(f"Wilson slope observed: {slope_o:.4g}  (B = {-2 * slope_o:.4g} A^2)")
    print(f"Delta slope (obs - ideal): {slope_o - slope_i:.4g}")

    fig, ax = plt.subplots(1, 3, figsize=(16, 5))

    im = ax[0].imshow(
        H.T,
        origin="lower",
        extent=[xedges[0], xedges[-1], yedges[0], yedges[-1]],
        cmap="viridis",
        aspect="auto",
    )
    ax[0].set_xlabel("log(I_ideal)")
    ax[0].set_ylabel("log(I_observed)")
    ax[0].set_title("2D Joint Histogram")
    fig.colorbar(im, ax=ax[0], label="Counts")

    ax[1].plot(q_c, ratio, "o-")
    ax[1].axhline(1.0, color="grey", lw=0.8)
    ax[1].set_xlabel("q (1/A)")
    ax[1].set_ylabel("sum I_obs / sum I_ideal")
    ax[1].set_title("Per-shell intensity ratio")

    ax[2].plot(q2_i, ln_i, "o", label="ideal")
    ax[2].plot(q2_o, ln_o, "s", label="observed")
    ax[2].plot(q2_i, slope_i * q2_i + (ln_i[0] - slope_i * q2_i[0]), "-", c="C0")
    ax[2].plot(q2_o, slope_o * q2_o + (ln_o[0] - slope_o * q2_o[0]), "-", c="C1")
    ax[2].set_xlabel("q^2 (1/A^2)")
    ax[2].set_ylabel("ln <I> per shell")
    ax[2].set_title("Wilson plot")
    ax[2].legend()

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
