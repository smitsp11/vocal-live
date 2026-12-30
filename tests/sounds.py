"""Test sounds made in code, and small tools for measuring what came out. No recordings anywhere."""
import numpy as np

SR = 44100


def tone(hz, seconds=2.0, level=0.5, sr=SR):
    """A steady pitch, same in both ears. Shape (samples, 2)."""
    t = np.arange(int(seconds * sr)) / sr
    y = level * np.sin(2 * np.pi * hz * t)
    return np.column_stack([y, y])


def fake_voice(seconds=2.0, hz=150, level=0.3, sr=SR):
    """A buzz with 40 harmonics that wobbles in pitch, roughly like a held sung note. Not a real voice."""
    t = np.arange(int(seconds * sr)) / sr
    phase = 2 * np.pi * hz * t + 0.8 * np.sin(2 * np.pi * 5 * t)      # 5 wobbles a second = vibrato
    y = sum(np.sin(k * phase) / k for k in range(1, 41))
    y = level * y / np.abs(y).max()
    return np.column_stack([y, y])


def noise(seconds=4.0, level=0.1, seed=0, sr=SR):
    y = level * np.random.default_rng(seed).standard_normal(int(seconds * sr))
    return np.column_stack([y, y])


def clicks(times, seconds, level=0.8, sr=SR):
    x = np.zeros((int(seconds * sr), 2))
    for t in times:
        x[int(t * sr)] = level
    return x


def db(ratio):
    return 20 * np.log10(max(ratio, 1e-15))


def rms(x):
    return float(np.sqrt(np.mean(np.square(x))))


def middle(x, part=0.5):
    """The middle of a sound, away from its start and end."""
    n = len(x); cut = int(n * (1 - part) / 2)
    return x[cut:n - cut]


def pitch(x, sr=SR):
    """The strongest pitch in Hz (peak of the spectrum, refined between FFT columns)."""
    y = x[:, 0] * np.hanning(len(x))
    s = np.log(np.abs(np.fft.rfft(y)) + 1e-20)
    k = int(np.argmax(s[1:-1])) + 1
    shift = 0.5 * (s[k - 1] - s[k + 1]) / (s[k - 1] - 2 * s[k] + s[k + 1])
    return (k + shift) * sr / len(y)


def everything_but(x, hz, width=60, sr=SR):
    """How loud all other pitches are next to the tone at hz, in dB. Lower = cleaner. Added hiss shows up here."""
    y = x[:, 0] * np.blackman(len(x))
    p = np.abs(np.fft.rfft(y)) ** 2
    f = np.fft.rfftfreq(len(y), 1 / sr)
    near = np.abs(f - hz) < width
    return 10 * np.log10(p[~near].sum() / p[near].sum() + 1e-20)


def band_db(x, lo, hi, sr=SR):
    """Strength of the pitches between lo and hi, in dB per second of sound."""
    p = np.abs(np.fft.rfft(x[:, 0])) ** 2 / len(x) ** 2
    f = np.fft.rfftfreq(len(x), 1 / sr)
    return 10 * np.log10(p[(f >= lo) & (f < hi)].sum() + 1e-30)


BANDS = [(200, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000), (16000, 20000)]
