"""Read a song file into numbers, and write numbers back out as a WAV.

Sound here is always an array of shape (samples, 2): one row per moment, left ear and right ear, as numbers around
-1..1. Most songs have 44,100 rows a second, which is also what the voice model needs, so other songs are converted to it.
"""
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
from scipy.io import wavfile


class Problem(Exception):
    """Something we can explain in plain words. The command shows the message and stops, with no Python error."""


def read_audio(path, sr=None):
    """Any sound file macOS can open (MP3, M4A, WAV, AIFF, FLAC, OGG, OPUS) -> (sound, sample rate). Give sr to convert to that rate."""
    if not Path(path).is_file():
        raise Problem(f"could not read {path}: there is no such file")
    kind = "LEF32" if sr is None else f"LEF32@{sr}"
    with tempfile.TemporaryDirectory() as folder:
        plain = Path(folder) / "decoded.wav"
        # The full path, because a name that starts with a dash would look like an option.
        # afconvert ships with macOS. LEF32 = 32-bit float samples, so decoding rounds nothing off and clips nothing.
        done = subprocess.run(["/usr/bin/afconvert", "-f", "WAVE", "-d", kind, "--no-filler",
                               "--src-quality", "127", "--src-complexity", "bats",
                               str(Path(path).absolute()), str(plain)],
                              capture_output=True, text=True)
        if done.returncode != 0:
            raise Problem(f"could not read {path}: it's damaged, or a type macOS can't open (webm is one)")
        sr, x = wavfile.read(plain)
    x = x.astype(np.float64)
    if x.ndim == 1:                              # mono: the same sound in both ears
        x = np.column_stack([x, x])
    if x.shape[1] != 2:
        raise Problem(f"{path} has {x.shape[1]} channels; this tool handles mono and stereo")
    if len(x) == 0:
        raise Problem(f"{path} has no sound in it")
    return x, sr


def write_wav(path, x, sr):
    """Sound -> 24-bit WAV. 24 bits puts the rounding noise near -140 dB, far below anything you can hear."""
    if np.abs(x).max() > 1:
        raise ValueError("this sound would clip; run set_level first")
    whole = np.round(x * (2 ** 23 - 1)).astype("<i4")                  # each sample as a 4-byte whole number
    three = whole.reshape(-1, 1).view(np.uint8)[:, :3]                 # keep the 3 bytes that hold 24 bits
    with wave.open(str(path), "wb") as w:
        w.setnchannels(x.shape[1])
        w.setsampwidth(3)
        w.setframerate(sr)
        w.writeframes(three.tobytes())


def write_exact(path, x, sr):
    """Sound -> 32-bit float WAV: no rounding to speak of, and peaks above 1 survive. For the separated voice, which has to
    keep its exact level so it can be subtracted from the song later."""
    wavfile.write(path, sr, x.astype(np.float32))
