"""Give the voice back its highs: breath, and the edges of consonants.

Cymbals and a singer's highs sit at the same pitches, so the voice model often removes both. The voice then sounds as if
there's a bag over the singer's head, and it comes and goes with the band. But nothing is lost: the band is the song
minus the voice, so whatever the model took from the voice is in the band. We take the band's highs and put them back
while the singer sings. The price is that some cymbals come back with them.
"""
import numpy as np
from scipy import signal
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

from .loudness import level_every

HIGHS_FROM = 4500       # Hz
TICK = 0.01             # seconds between measurements of the voice


def only_highs(x, sr):
    """What's above HIGHS_FROM. The filter runs forwards and then backwards, which cancels its delay. Without that the
    highs would arrive late and not line up with the voice they came from."""
    return signal.sosfiltfilt(signal.butter(2, HIGHS_FROM, "high", fs=sr, output="sos"), x, axis=0)


def give_back_highs(voice, band, sr, between_words):
    """The highs to add to the voice: all of them during singing, `between_words` of them (0 to 1) when it rests."""
    level = level_every(voice, sr, TICK, smooth=3)
    singing = np.clip((level - np.percentile(level, 95) + 24) / 10, 0, 1)    # 0 at 24 dB under loud singing, 1 at 14
    singing = gaussian_filter1d(maximum_filter1d(singing, 12), 5)            # open just before a word, close softly after
    times = np.arange(len(voice)) / sr
    singing = np.interp(times, np.arange(len(singing)) * TICK, singing)[:, None]
    return only_highs(band, sr) * (between_words + (1 - between_words) * singing)
