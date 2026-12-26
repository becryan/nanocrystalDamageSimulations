"""
Simulate the diffraction pattern of a nanocrystal.

Atoms are binned onto a real-space grid (one density map per element),
Fourier transformed, multiplied by the element's atomic form factor
(fq_dam, which takes the electron occupancy so damaged atoms can be
simulated) and summed. Intensity is |F|^2.

Array axes are (x, y) in 2D and (x, y, z) in 3D. All outputs are
fftshift-ed so q = 0 is at the centre pixel.
"""

import numpy as np
from numpy.fft import fftn, fftshift, fftfreq

from fqdam import fq_dam as fq

# Neutral electron occupancies (p1s, p2, p3) by atomic number
NEUTRAL_OCCUPANCY = {
    6: (2, 4, 0),  # C: 1s2 2s2 2p2
    7: (2, 5, 0),  # N: 1s2 2s2 2p3
    8: (2, 6, 0),  # O: 1s2 2s2 2p4
    16: (2, 8, 6),  # S: 1s2 2s2 2p6 3s2 3p4
}


def simulate_diffraction(crystal, dims=2, NGRID=256, occupancy=None, extent=None):
    """Simulate the diffraction pattern of a crystal.

    Args:
        crystal: array of atom rows [x, y, Z] or [x, y, z, Z]; the atomic
            number is the last column and the first `dims` columns are the
            coordinates used.
        dims: 2 or 3.
        NGRID: grid size, an int (same on every axis) or a tuple of `dims`
            ints.
        occupancy: optional dict {Z: (p1s, p2, p3)} overriding the neutral
            electron occupancies, to simulate electronic damage.
        extent: optional (lo, span), each of length `dims`, giving the fixed
            real-space box the grid covers. By default the box is the
            crystal's own bounding box, so the q scale changes with the
            crystal and strain is partly absorbed by the grid. Pass the same
            extent for every crystal you want to compare. Atoms outside the box are clipped into the edge pixels.

    Returns:
        intensity: |F|^2 on the grid.
        q_grid: array of shape (dims, *grid) with the q components in 1/A
            (q = 1/d, no 2*pi).
        radial_q: |q| on the grid.
    """
    if dims not in (2, 3):
        raise ValueError("dims must be 2 or 3")
    crystal = np.asarray(crystal)
    coords = crystal[:, :dims]
    Zs = crystal[:, -1].astype(int)

    shape = (NGRID,) * dims if np.isscalar(NGRID) else tuple(NGRID)
    if len(shape) != dims:
        raise ValueError("NGRID must be an int or have one entry per dimension")

    occ = dict(NEUTRAL_OCCUPANCY)
    if occupancy:
        occ.update(occupancy)
    missing = sorted(set(Zs) - set(occ))
    if missing:
        raise ValueError(f"No electron occupancy for atomic numbers {missing}")

    # real-space grid spanning the crystal, or the fixed extent if given
    if extent is None:
        lo = coords.min(axis=0)
        span = coords.max(axis=0) - lo
    else:
        lo, span = (np.asarray(e, dtype=float) for e in extent)
    step = np.where(span > 0, span / np.array(shape), 1.0)
    idx = np.clip(((coords - lo) / step).astype(int), 0, np.array(shape) - 1)

    # q grid consistent with the FFT spacing, centred like the shifted FFT
    axes = [fftshift(fftfreq(n, d=d)) for n, d in zip(shape, step)]
    q_grid = np.stack(np.meshgrid(*axes, indexing="ij"))
    radial_q = np.sqrt((q_grid**2).sum(axis=0))

    F_total = np.zeros(shape, dtype=complex)
    for Z in np.unique(Zs):
        rho = np.zeros(shape, dtype=float)
        np.add.at(rho, tuple(idx[Zs == Z].T), 1.0)
        F_total += fftshift(fftn(rho)) * fq(radial_q, *occ[int(Z)], int(Z))

    return np.abs(F_total) ** 2, q_grid, radial_q


if __name__ == "__main__":
    import matplotlib.pyplot as plt

    from build_nanocrystal import crystal_from_pdb_2d
    from utils import plot_crystal_3d

    newcrystal = crystal_from_pdb_2d("1JA6.pdb", ncell=4, a=39.0, b=39.0)
    plot_crystal_3d(newcrystal, s=1)

    intensity, _, _ = simulate_diffraction(newcrystal, dims=2, NGRID=256)
    plt.imshow(np.sqrt(intensity).T, origin="lower")
    plt.show()
