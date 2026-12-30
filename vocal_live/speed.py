"""Slow a song down without changing its pitch: cut the wave into short overlapping pieces and lay them further apart.

`speed` is a fraction of the original: 0.9 means 90% speed, so the song gets 1 / 0.9 = 11% longer.
"""
import numpy as np


def slow_keep_pitch(x, speed, sr):
    """WSOLA: "waveform similarity overlap-add". For each new piece:

      1. work out roughly where in the song it should come from
      2. look 12 ms either side for the spot whose wave best lines up with the end of the piece before it
      3. fade the old piece out while the new one fades in

    Step 2 is the trick. A sung note is a wave that repeats, so joining at matching points hides the join. The other
    well-known way (a phase vocoder) takes the sound apart into pitches, and that is known to sound watery.
    """
    if speed == 1:
        return x
    half = round(0.025 * sr)                     # each piece is 50 ms and overlaps the next by half
    size = 2 * half
    reach = round(0.012 * sr)                    # 24 ms in all: one full wave of a voice as low as 42 Hz
    fade = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)      # overlapping fades add up to exactly 1

    pad = size + half + reach                    # silence around the song so we never read past its ends
    song = np.vstack([np.zeros((pad, 2)), x, np.zeros((pad + size, 2))])
    energy = np.concatenate([[0], np.cumsum(np.sum(song ** 2, axis=1))])
    length = round(len(x) / speed)
    out = np.zeros((length + 2 * size, 2))

    previous = None
    for k in range(-1, length // half + 1):
        # 1. The middle of this piece lands at (k + 1) * half in the new song. Find the same moment in the old one.
        guess = pad + round((k + 1) * half * speed) - half
        start = guess
        if previous is not None:
            # 2. What would naturally follow the previous piece, and which nearby spot looks most like it?
            wanted = song[previous + half:previous + size]
            if np.sum(wanted ** 2) > 1e-12:      # in silence there is nothing to line up
                first = guess - reach
                area = song[first:guess + reach + half]
                match = sum(np.correlate(area[:, c], wanted[:, c], mode="valid") for c in (0, 1))
                spots = np.arange(first, guess + reach + 1)
                loud = energy[spots + half] - energy[spots]
                start = first + int(np.argmax(match / np.sqrt(loud + 1e-9)))   # judge the shape, not the volume
        # 3. Both ears move by the same amount, so the singer stays in the same place.
        at = (k + 1) * half
        out[at:at + size] += song[start:start + size] * fade[:, None]
        previous = start
    return out[half:half + length]
