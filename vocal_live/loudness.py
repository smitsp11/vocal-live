"""Measure how loud a sound is, and set how loud the result is without clipping.

Clipping is what happens when a wave is louder than the file can hold: its tops get cut flat, and that buzzes. We only
ever turn one volume knob for the whole song, so the quiet and loud parts keep their shape.
"""
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d

from .tone import high_pass, high_shelf


def level_every(x, sr, seconds, smooth=0):
    """How strong x is, in dB, measured once every `seconds`. `smooth` averages each answer with its neighbours."""
    step = round(seconds * sr)
    power = np.mean(x[:len(x) // step * step].reshape(-1, step * x.shape[1]) ** 2, axis=1)
    if smooth:
        power = gaussian_filter1d(power, smooth)
    return 10 * np.log10(power + 1e-12)          # the tiny number stands in for silence, which has no level in dB


def loudness(x, sr):
    """How loud it sounds, in LUFS (the scale streaming services use; ITU-R BS.1770). Higher = louder, 0 = the top."""
    # Ears hear highs more easily than lows, so weight the sound the same way before measuring.
    heard = high_pass(high_shelf(x, sr, 1500, 4.0), sr, 38, q=0.5)
    power = np.concatenate([[0], np.cumsum(np.sum(heard ** 2, axis=1))])
    block, step = round(0.4 * sr), round(0.1 * sr)                     # measure 0.4 s at a time, every 0.1 s
    starts = np.arange(0, max(1, len(x) - block + 1), step)
    ends = np.minimum(starts + block, len(x))
    blocks = (power[ends] - power[starts]) / (ends - starts)
    to_lufs = lambda p: -0.691 + 10 * np.log10(p)
    # Leave out silence, then leave out anything more than 10 below the average, so pauses don't count as "quiet".
    blocks = blocks[blocks > 10 ** ((-70 + 0.691) / 10)]
    if len(blocks) == 0:
        return -np.inf
    blocks = blocks[to_lufs(blocks) > to_lufs(blocks.mean()) - 10]
    return float(to_lufs(blocks.mean()))


def true_peak(x):
    """The highest point of the real wave. It can rise above every sample, between two of them, so we draw 4 points
    for each sample and look at those. Done in 1-million-sample stretches to keep memory low."""
    top, stretch, edge = 0.0, 2 ** 20, 64
    for start in range(0, len(x), stretch):
        piece = x[max(0, start - edge):start + stretch + edge]         # overlap, so no peak hides at a cut
        top = max(top, float(np.abs(signal.resample_poly(piece, 4, 1, axis=0)).max()))
    return max(top, float(np.abs(x).max()))


def set_level(x, sr, target=-16.0, ceiling_db=-1.0):
    """Turn the volume so it sounds as loud as `target`, or as close as we can get with peaks under `ceiling_db`.
    If the peaks get in the way, the result is quieter than the target. We choose quiet over squashed."""
    now = loudness(x, sr)
    if now == -np.inf:                           # silence, or close to it: boosting would only raise noise
        return x
    wanted = 10 ** ((target - now) / 20)
    allowed = 10 ** (ceiling_db / 20) / true_peak(x)
    return x * min(wanted, allowed)
