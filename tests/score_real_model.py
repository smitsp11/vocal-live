"""Run the real voice model on a mix where we know the right answer, and score it.   Not part of the normal tests.

    python tests/score_real_model.py a-clean-voice.wav

The band is made in code (drums, bass, chords), so nothing here belongs to anyone else. A voice over made-up music is far
easier than a real song: good scores show that the model runs correctly, not that real songs will come out clean.

The scores are the ones used for this model elsewhere, following ZFTurbo's MIT code (see CREDITS.md). Higher is better:
  SDR        how close the result is to the true voice, in dB
  fullness   how little of the voice is missing (100 = nothing)
  bleedless  how little was added that isn't voice (100 = nothing)
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfilt

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vocal_live import download, files, separate

SR, SECONDS = 44100, 32


def mel_filters(n_fft=4096, count=512):
    """Overlapping triangles that group pitches the way hearing does (same recipe as librosa's default)."""
    step, corner, growth = 200 / 3, 1000.0, np.log(6.4) / 27
    top = corner / step + np.log(SR / 2 / corner) / growth
    mel = np.linspace(0, top, count + 2)
    edges = np.where(mel < corner / step, mel * step, corner * np.exp(growth * (mel - corner / step)))
    hz = np.fft.rfftfreq(n_fft, 1 / SR)
    rise = (hz - edges[:-2, None]) / np.diff(edges)[:-1, None]
    fall = (edges[2:, None] - hz) / np.diff(edges)[1:, None]
    return np.maximum(0, np.minimum(rise, fall)) * (2 / (edges[2:] - edges[:-2]))[:, None]


def scores(truth, guess):
    def decibels(x):
        x = torch.from_numpy(x.T.copy()).float()
        size = torch.stft(x, 4096, 1024, window=torch.hann_window(4096), return_complex=True, pad_mode="constant").abs()
        db = 20 * torch.log10((torch.from_numpy(mel_filters()).float() @ size).clamp(min=1e-10))
        return db.clamp(min=float(db.max()) - 80)
    diff = decibels(guess) - decibels(truth)
    added, missing = diff[diff > 0], -diff[diff < 0]
    average = lambda d: float(d.mean()) if len(d) else 0.0
    sdr = 10 * np.log10((np.sum(truth ** 2) + 1e-8) / (np.sum((truth - guess) ** 2) + 1e-8))
    return f"SDR {sdr:6.2f} dB   fullness {100 / (1 + average(missing)):6.2f}   bleedless {100 / (1 + average(added)):6.2f}"


def make_band():
    """Drums, bass and four chords at 100 beats a minute."""
    rng = np.random.default_rng(0)
    band = np.zeros((SECONDS * SR, 2))

    def add(start, sound, level, side=0.5):
        a = int(start * SR)
        sound = sound[:len(band) - a]
        band[a:a + len(sound)] += level * sound[:, None] * [1 - side, side]

    def note(hz, seconds, harmonics):
        t = np.arange(int(seconds * SR)) / SR
        wave = sum(np.sin(2 * np.pi * hz * k * t) / k for k in range(1, harmonics + 1))
        return wave * np.minimum(1, t / 0.01) * np.exp(-1.2 * t)

    beat = 0.6
    t = np.arange(int(0.25 * SR)) / SR
    kick = np.sin(2 * np.pi * (50 * t + 5 * (1 - np.exp(-30 * t)))) * np.exp(-14 * t)
    snare = rng.normal(0, 0.4, len(t)) * np.exp(-20 * t)
    hat = sosfilt(butter(4, 7000, "high", fs=SR, output="sos"), rng.normal(0, 0.5, len(t))) * np.exp(-50 * t)
    chords = [(110, [220, 261.6, 329.6]), (87.3, [174.6, 220, 261.6]), (130.8, [196, 261.6, 329.6]), (98, [196, 246.9, 293.7])]
    for i in range(int(SECONDS / beat)):
        low, high = chords[i // 4 % 4]
        add(i * beat, kick if i % 2 == 0 else snare, 0.8)
        add(i * beat, hat, 0.4, 0.7)
        add((i + 0.5) * beat, hat, 0.4, 0.7)
        add(i * beat, note(low / 2, beat, 6), 0.4)
        if i % 4 == 0:
            for j, hz in enumerate(high):
                add(i * beat, note(hz, 4 * beat, 12), 0.18, 0.25 + 0.25 * j)
    return band


def make_test(voice_file):
    line, _ = files.read_audio(voice_file, SR)
    line = np.concatenate([line, np.zeros((SR // 2, 2))])
    voice = np.tile(line, (SECONDS * SR // len(line) + 1, 1))[:SECONDS * SR]
    band = make_band()
    voice, band = [0.1 * x / np.sqrt(np.mean(x ** 2)) for x in (voice, band)]        # equally strong
    return voice, band


if __name__ == "__main__":
    voice, band = make_test(sys.argv[1])
    print("untouched mix  ", scores(voice, voice + band))
    path = download.get_model(yes=False)
    start = time.time()
    find_mask = separate.load(path)
    loaded = time.time()
    guess = separate.isolate(voice + band, find_mask)
    print("separated voice", scores(voice, guess))
    print(f"loading {loaded - start:.1f} s, separating {SECONDS} s of sound {time.time() - loaded:.1f} s")
    if len(sys.argv) > 2:                                   # a folder to listen in; keep it outside the repo
        for name, x in [("mix", voice + band), ("true-voice", voice), ("separated", guess)]:
            files.write_exact(Path(sys.argv[2]) / f"{name}.wav", x, SR)
