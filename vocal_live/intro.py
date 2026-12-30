"""Skip the instrumental intro, so the song starts with the singer."""
import numpy as np

from .loudness import level_every

LEAD = 1.0              # seconds to keep before the first word, so its breath isn't clipped
TICK = 0.1              # seconds between measurements of the voice
FADE = 0.5              # seconds to fade in, so the band doesn't start abruptly


def singing_start(vocal, sr):
    """Seconds until the singing starts, or None if there isn't any.

    The rule: measure the voice every 0.1 s. A moment counts as voice if it's within 25 dB of the song's loud singing,
    which leaves out faint leftovers of the band. Singing starts at the first such moment where the voice also fills at
    least 0.8 of the next 2 seconds, which leaves out a single short sound.
    """
    if not vocal.any():
        return None
    level = level_every(vocal, sr, TICK)
    is_voice = level > np.percentile(level, 95) - 25
    for i in np.flatnonzero(is_voice):
        if is_voice[i:i + 20].sum() >= 8:
            return i * TICK
    return None


def cut_intro(x, vocal, sr):
    """The sound without its intro, and a line that says what was cut. `vocal` only tells us where the singing is."""
    start = singing_start(vocal, sr)
    if start is None:
        return x, "Couldn't tell where the singing starts, so nothing was cut."
    if start - LEAD < 1:                         # not worth cutting less than a second
        return x, "The singing starts almost straight away, so nothing was cut."
    y = x[round((start - LEAD) * sr):].copy()
    n = round(FADE * sr)
    y[:n] *= (0.5 - 0.5 * np.cos(np.pi * np.arange(n) / n))[:, None]
    return y, f"Cut the first {start - LEAD:.1f} s, because the singing starts at {start:.1f} s (--keep-intro keeps it)."
