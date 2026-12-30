"""Gentle tone shaping: turn the lows or the highs up or down a little, like the bass and treble knobs on a stereo.

Each filter is a "biquad": every output sample is a mix of the last 3 inputs and the last 2 outputs. The recipes for
the mixing amounts are the standard ones from Robert Bristow-Johnson's "Audio EQ Cookbook".
"""
import numpy as np
from scipy import signal

SMOOTH = 0.7071         # how sharply a filter bends ("Q"). This is the sharpest bend without a bump


def _run(x, b, a):
    b, a = np.array(b) / a[0], np.array(a) / a[0]
    return signal.sosfilt([[*b, *a]], x, axis=0)


def low_shelf(x, sr, hz, db):
    """Move everything below hz by db decibels. The highs stay put."""
    A = 10 ** (db / 40)
    w = 2 * np.pi * hz / sr
    c, s = np.cos(w), np.sqrt(A) * np.sin(w) / SMOOTH
    return _run(x,
                [A * ((A + 1) - (A - 1) * c + s), 2 * A * ((A - 1) - (A + 1) * c), A * ((A + 1) - (A - 1) * c - s)],
                [(A + 1) + (A - 1) * c + s, -2 * ((A - 1) + (A + 1) * c), (A + 1) + (A - 1) * c - s])


def high_shelf(x, sr, hz, db):
    """Move everything above hz by db decibels. The lows stay put."""
    A = 10 ** (db / 40)
    w = 2 * np.pi * hz / sr
    c, s = np.cos(w), np.sqrt(A) * np.sin(w) / SMOOTH
    return _run(x,
                [A * ((A + 1) + (A - 1) * c + s), -2 * A * ((A - 1) + (A + 1) * c), A * ((A + 1) + (A - 1) * c - s)],
                [(A + 1) - (A - 1) * c + s, 2 * ((A - 1) - (A + 1) * c), (A + 1) - (A - 1) * c - s])


def high_pass(x, sr, hz, q=SMOOTH):
    """Remove what is below hz: rumble, mic bumps, leftover bass."""
    w = 2 * np.pi * hz / sr
    c, s = np.cos(w), np.sin(w) / (2 * q)
    return _run(x, [(1 + c) / 2, -(1 + c), (1 + c) / 2], [1 + s, -2 * c, 1 - s])
