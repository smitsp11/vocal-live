"""Turn the drums down without a second model.

Draw a sound as a picture, time going across and pitch going up, and the two kinds of sound look different. A held note
stays at one pitch, so it's a line going across. A drum hit is every pitch at once for a moment, so it's a line going
up. We keep the lines that go across and fade the ones that go up. (This is known as "harmonic-percussive separation".)

It isn't perfect: the ring of a tuned drum is a held note too, so it stays, and the pluck of a guitar gets softer.
"""
import numpy as np
from scipy import signal
from scipy.ndimage import median_filter

WINDOW = 4096           # samples in each column of the picture: 0.09 s, long enough to tell low notes apart
HOP = WINDOW // 4       # samples from one column to the next
ACROSS = UP = 41        # look 41 columns across (about 1 s) for held notes, and 41 pitches up (about 440 Hz) for hits
STRETCH = 1024          # columns to do at a time (about 24 s), because a whole song at once takes gigabytes
EDGE = 32               # extra columns on each side of a stretch, so its ends come out the same as its middle


def turn_down_drums(x, sr, strength):
    """The same sound with its drums faded. strength: 0 = untouched, 1.5 = drums well down, more = held notes suffer."""
    if strength == 0:
        return x
    out = np.zeros_like(x)
    for start in range(0, len(x), STRETCH * HOP):
        end = min(start + STRETCH * HOP, len(x))
        first = max(0, start - EDGE * HOP)
        piece = _fade_hits(x[first:end + EDGE * HOP], sr, strength)
        out[start:end] = piece[start - first:end - first]
    return out


def _fade_hits(x, sr, strength):
    _, _, picture = signal.stft(x.T, sr, nperseg=WINDOW, noverlap=WINDOW - HOP)        # (left/right, pitches, columns)
    size = np.abs(picture).mean(axis=0)          # one answer for both ears, so nothing moves from side to side

    # The middle value of a row of neighbours ignores anything brief. Along time that leaves only what's held, and
    # along pitch it leaves only what fills every pitch.
    held = median_filter(size, (1, ACROSS))
    hits = median_filter(size, (UP, 1))
    keep = held ** 2 / (held ** 2 + (strength * hits) ** 2 + 1e-12)    # near 1 on a held note, near 0 on a hit
    _, y = signal.istft(picture * keep, sr, nperseg=WINDOW, noverlap=WINDOW - HOP)
    return y.T[:len(x)]
