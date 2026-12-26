"""Helpers for turning simulated patterns into histograms."""

import numpy as np


def compute_hist2d(a, b, bins=200, log=True):
    """2D joint histogram of two same-shaped intensity arrays.

    Args:
        a, b: arrays of intensities (e.g. ideal and observed).
        bins: passed to np.histogram2d.
        log: histogram log(I + 1e-12) instead of I.

    Returns:
        The np.histogram2d tuple (H, xedges, yedges).
    """
    x = np.asarray(a).ravel()
    y = np.asarray(b).ravel()
    if log:
        x = np.log(x + 1e-12)
        y = np.log(y + 1e-12)
    return np.histogram2d(x, y, bins=bins)
