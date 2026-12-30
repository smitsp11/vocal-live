"""Put a sound in a room.

Clap once in a room and you hear the clap, a few separate echoes off the nearest walls, then a wash of thousands of
echoes dying away. That recording of a clap is all you need: every sample of a song is a tiny clap, so adding up the
room's answer to each one (a "convolution") gives the song in that room. Here we build the clap recording in code.
"""
import numpy as np
from scipy import signal

from .tone import high_pass

# The first few wall echoes: milliseconds after the gap, and strength. Different in each ear, so it feels wide.
EARLY = [[(0.0, 0.50), (7.1, 0.38), (13.7, 0.33), (22.3, 0.25), (31.9, 0.19)],
         [(1.3, 0.48), (8.9, 0.36), (16.1, 0.31), (25.7, 0.24), (34.3, 0.18)]]


def make_room(sr, seconds, gap_ms):
    """Build the room's answer to one clap. Shape (samples, 2).

    seconds  how long the wash takes to fade by 60 dB, the usual way to give a room's size ("RT60")
    gap_ms   the wait before the first echo. It keeps the words clear and makes the room feel bigger.
    """
    n = round((1.2 * seconds + 0.1) * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(7)               # fixed seed: the same room every time

    # The wash: random noise, split into lows / middles / highs, each with its own fade.
    # Air and soft surfaces swallow highs first, so highs fade in half the time. Without that it sounds like hiss.
    hiss = rng.standard_normal((n, 2))
    lows = signal.sosfiltfilt(signal.butter(2, 400, "low", fs=sr, output="sos"), hiss, axis=0)
    highs = signal.sosfiltfilt(signal.butter(2, 4500, "high", fs=sr, output="sos"), hiss, axis=0)
    middles = hiss - lows - highs
    fade = lambda rt60: 10 ** (-3 * t / rt60)[:, None]                 # -60 dB (a thousandth) after rt60 seconds
    wash = lows * fade(seconds) + middles * fade(seconds) + highs * fade(seconds / 2)

    # The wash builds up over 20 ms, after the first wall echoes have started.
    wash *= np.clip((t - 0.010) / 0.020, 0, 1)[:, None]
    wash /= np.sqrt(np.sum(wash ** 2, axis=0))

    clap = 0.8 * wash
    for ear in (0, 1):
        for ms, strength in EARLY[ear]:
            clap[round(ms / 1000 * sr), ear] += 0.6 * strength

    clap = high_pass(clap, sr, 180)              # no low notes in the echo: they pile up and sound muddy
    clap /= np.sqrt(np.sum(clap ** 2, axis=0))   # total strength 1, so db below means what it says
    return np.vstack([np.zeros((round(gap_ms / 1000 * sr), 2)), clap])


def echo(x, sr, seconds, db, gap_ms):
    """Only the echo of x, without x itself. db is how loud it is next to x (-10 = clearly there). It stops where x stops."""
    return 10 ** (db / 20) * signal.oaconvolve(x, make_room(sr, seconds, gap_ms), axes=0)[:len(x)]
