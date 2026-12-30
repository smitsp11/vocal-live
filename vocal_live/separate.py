"""Pull the singer's voice out of a song.

The song goes through in 8-second pieces that overlap by half. Each piece fades into the next, so the joins are quiet.
"""
import pickle

import numpy as np
import torch

from .files import Problem
from .network import HOP, N_FFT, SR, VoiceModel, pitch_bands

PIECE = 8 * SR          # what the model was trained on
STEP = PIECE // 2


def isolate(x, find_mask, progress=None):
    """Song (samples, 2) at 44.1 kHz -> the voice, same shape. find_mask turns a piece's picture into its mask."""
    window = torch.hann_window(N_FFT)
    picture = lambda wave: torch.stft(wave, N_FFT, HOP, window=window, return_complex=True)     # (2, pitches, time)
    fade = np.sin(np.pi * (np.arange(PIECE) + 0.5) / PIECE)[:, None] ** 2

    # Mirror the song past both ends, so its first and last seconds sit in the middle of a piece too.
    after = STEP + (-len(x)) % STEP
    song = np.pad(x, ((STEP, after), (0, 0)), mode="reflect").astype(np.float32)
    voice, weight = np.zeros_like(song), np.zeros((len(song), 1), np.float32)

    starts = range(0, len(song) - PIECE + 1, STEP)
    for i, start in enumerate(starts):
        piece = torch.from_numpy(song[start:start + PIECE].T.copy())
        spec = picture(piece)
        kept = torch.istft(spec * find_mask(spec), N_FFT, HOP, window=window, length=PIECE)
        voice[start:start + PIECE] += kept.numpy().T * fade
        weight[start:start + PIECE] += fade
        if progress:
            progress((i + 1) / len(starts))
    return (voice / weight)[STEP:STEP + len(x)].astype(np.float64)


def mask_finder(net, device):
    """Wrap the network so it takes a picture and gives back a mask of the same shape."""
    bands = [torch.from_numpy(b) for b in pitch_bands()]
    rows = torch.cat(bands)                                            # the bands overlap, so some pitches come twice
    times_used = torch.bincount(rows, minlength=N_FFT // 2 + 1)

    def find_mask(spec):
        ears, pitches, time = spec.shape
        # Line the numbers up as the model expects: time, then pitch, then left/right, then the two complex parts.
        x = torch.view_as_real(spec[:, rows]).permute(2, 1, 0, 3).reshape(1, time, -1)
        with torch.inference_mode():
            out = net(x.to(device)).cpu()
        out = torch.view_as_complex(out.view(time, len(rows), ears, 2).contiguous()).permute(2, 1, 0)
        # A pitch that sits in two bands got two answers: average them.
        mask = torch.zeros_like(spec).index_add_(1, rows, out) / times_used[:, None]
        mask[:, 0] = 0                                                 # 0 Hz is not a sound
        return mask
    return find_mask


def load_weights(path):
    """Read the weights and nothing else. A .ckpt file can hide code that runs when it's opened; weights_only blocks it."""
    try:
        weights = torch.load(path, map_location="cpu", weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError) as problem:
        raise Problem(f"{path} isn't a plain weights file, so it was not opened. Delete it and run the command "
                           f"again to download a fresh copy.") from problem
    return weights.get("state_dict", weights)


def fill(net, weights):
    try:
        net.load_state_dict(weights, strict=True)                      # strict: every name and size must match
    except RuntimeError as problem:
        raise Problem("the weights file doesn't match this model. Delete it and run the command again.") from problem
    return net.eval()


def load(path):
    """Weights file -> a function that finds the voice, on the graphics chip if there is one we can use."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    return mask_finder(fill(VoiceModel(), load_weights(path)).to(device), device)
