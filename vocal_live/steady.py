"""Hold the music at one level, a fixed distance under the singing, however loud the song gets."""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from .loudness import level_every

TICK = 0.1              # seconds between measurements


def singing_level(voice, sr):
    """How loud the singer is while singing, in dB. Anything 15 dB under the loud parts is a rest, so it doesn't count."""
    level = level_every(voice, sr, TICK)
    singing = level[level >= np.percentile(level, 95) - 15]
    return 10 * np.log10(np.mean(10 ** (singing / 10)))


def hold_steady(music, level_db, sr, max_boost_db):
    """Turn the volume slowly, over about 3 seconds, so any few seconds are as loud as any other.

    Slowly, because a beat is over long before the volume moves: the beats keep their punch. The limit on the boost
    keeps a nearly silent break from being blown up into noise.
    """
    now = level_every(music, sr, TICK, smooth=15)
    change = gaussian_filter1d(np.minimum(level_db - now, max_boost_db), 10)
    middles = (np.arange(len(change)) + 0.5) * TICK
    return music * 10 ** (np.interp(np.arange(len(music)) / sr, middles, change) / 20)[:, None]
