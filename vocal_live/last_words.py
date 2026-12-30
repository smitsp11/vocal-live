"""Find the last word before each real stop in the singing.

A loud echo on top of singing blurs it. A loud echo on the last word of a line has the silence after it to itself.
"""
import numpy as np
from scipy.ndimage import percentile_filter

from .loudness import level_every

TICK = 0.01             # seconds between measurements of the voice
STOP_DB = 7             # this far under the loud singing around it, the voice may have stopped
SHORTEST = 0.25         # seconds. Anything briefer is a gap inside a word
LONG = 1.5              # seconds. A dip longer than this could also be a verse sung quietly...
LONG_DB = 17            # ...so it has to fall this far to count as a stop


def last_words(voice, sr, seconds_per_echo, seconds_apart):
    """When each chosen last word ends, in seconds.

    Every dip in the voice after loud singing scores depth x length, and the best ones win: at most one for every
    `seconds_per_echo` of song, and never closer than `seconds_apart`. Because they compete, a singer who hardly ever
    stops still gets a few, on the biggest dips there are.
    """
    dip = _dips(voice, sr)
    changes = np.flatnonzero(np.diff(np.r_[0, (dip > STOP_DB).astype(int), 0]))
    stops = []
    for start, end in zip(changes[::2], changes[1::2]):
        seconds, before = (end - start) * TICK, dip[max(0, start - 60):start]
        long_enough = seconds >= SHORTEST
        was_singing = len(before) == 60 and np.mean(before < STOP_DB + 1) > 0.5        # most of the 0.6 s before it
        only_quieter = seconds > LONG and dip[start:end].max() < LONG_DB
        if long_enough and was_singing and not only_quieter:
            stops.append((dip[start:end].sum() * TICK, start * TICK))

    chosen = []
    for _, at in sorted(stops, reverse=True):
        if len(chosen) < len(dip) * TICK / seconds_per_echo and all(abs(at - other) >= seconds_apart for other in chosen):
            chosen.append(at)
    return sorted(chosen)


def _dips(voice, sr):
    """How many dB the voice is under the loud singing around it, every 10 ms.

    "Around it" is the nearest 8 seconds, not the whole song. Otherwise a quiet first verse would look like one long
    stop next to a loud chorus.
    """
    level = level_every(voice, sr, TICK, smooth=3)
    every_tenth = percentile_filter(level[::10], 90, size=80, mode="nearest")          # 80 x 0.1 s = 8 s
    loud = np.interp(np.arange(len(level)), np.arange(0, len(level), 10), every_tenth)
    loud = np.maximum(loud, np.percentile(level, 95) - 20)             # in a long break, don't call leftovers loud
    return np.minimum(loud - level, 25)                                # past 25 dB, quieter is no more of a stop
