"""The shape of the voice model: Mel-Band RoFormer (Wang, Lu and Won, arXiv 2310.01809).

This file has no knowledge in it, only the layers. The knowledge is in the weights file by Kimberley Jensen. The
layers were rewritten here in plain PyTorch, following the MIT-licensed code by Phil Wang (lucidrains) and Roman
Solovyev (ZFTurbo); see CREDITS.md. Names such as `to_qkv` must stay as they are, to match the names in that file.

What it does, in order:
  1. BandSplit       group the 1025 pitches into 60 bands, narrow at low pitch and wide at high, like hearing
  2. layers          6 rounds of "look along time, then look across the bands". This is where it works out who sings
  3. MaskEstimator   for every pitch and moment, say how much to keep and how to shift its timing
"""
import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

SR, N_FFT, HOP = 44100, 2048, 441       # the model only understands 44.1 kHz stereo, cut up exactly like this


def pitch_bands(count=60):
    """Which of the 1025 pitches each band covers. Neighbouring bands overlap by half."""
    # The mel scale (Slaney's version): even steps up to 1000 Hz, then steps that grow with the pitch.
    step, corner, growth = 200 / 3, 1000.0, np.log(6.4) / 27
    top = corner / step + np.log(SR / 2 / corner) / growth
    mel = np.linspace(0, top, count + 2)
    edges = np.where(mel < corner / step, mel * step, corner * np.exp(growth * (mel - corner / step)))
    hz = np.fft.rfftfreq(N_FFT, 1 / SR)
    bands = [np.flatnonzero((hz > edges[i]) & (hz < edges[i + 2])) for i in range(count)]
    bands[0] = np.union1d(bands[0], [0])                               # the bands miss the very first and last pitch
    bands[-1] = np.union1d(bands[-1], [len(hz) - 1])
    return bands


class Norm(nn.Module):
    """Bring every vector to the same length, then let the model scale each number."""
    def __init__(self, size):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(size))

    def forward(self, x):
        return F.normalize(x, dim=-1) * x.shape[-1] ** 0.5 * self.gamma


class Rotary(nn.Module):
    """Mark each item's place in the line by rotating its numbers a little further than the one before."""
    def __init__(self, size):
        super().__init__()
        self.freqs = nn.Parameter(1 / 10000 ** (torch.arange(0, size, 2).float() / size), requires_grad=False)

    def forward(self, x):
        angle = torch.arange(x.shape[-2], device=x.device, dtype=x.dtype)[:, None] * self.freqs
        a, b = x[..., 0::2], x[..., 1::2]
        turned = torch.stack([a * angle.cos() - b * angle.sin(), b * angle.cos() + a * angle.sin()], dim=-1)
        return turned.flatten(-2)


class Attention(nn.Module):
    """Every item looks at every other item in the line and gathers what is useful to it."""
    def __init__(self, size, heads=8, head_size=64):
        super().__init__()
        self.heads = heads
        self.rotary_embed = Rotary(head_size)
        self.norm = Norm(size)
        self.to_qkv = nn.Linear(size, heads * head_size * 3, bias=False)
        self.to_gates = nn.Linear(size, heads)
        self.to_out = nn.Sequential(nn.Linear(heads * head_size, size, bias=False))

    def forward(self, x):                                              # x: (batch, items, size)
        x = self.norm(x)
        batch, items, _ = x.shape
        q, k, v = self.to_qkv(x).view(batch, items, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(self.rotary_embed(q), self.rotary_embed(k), v)
        out = out * self.to_gates(x).sigmoid().transpose(1, 2)[..., None]      # each head can turn itself down
        return self.to_out(out.transpose(1, 2).reshape(batch, items, -1))


class FeedForward(nn.Module):
    """Think about each item on its own."""
    def __init__(self, size):
        super().__init__()
        self.net = nn.Sequential(Norm(size), nn.Linear(size, 4 * size), nn.GELU(), nn.Identity(),
                                 nn.Linear(4 * size, size))

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.layers = nn.ModuleList([nn.ModuleList([Attention(size), FeedForward(size)])])
        self.norm = Norm(size)

    def forward(self, x):
        for look, think in self.layers:
            x = x + look(x)
            x = x + think(x)
        return self.norm(x)


class BandSplit(nn.Module):
    def __init__(self, size, widths):
        super().__init__()
        self.widths = widths
        self.to_features = nn.ModuleList([nn.Sequential(Norm(w), nn.Linear(w, size)) for w in widths])

    def forward(self, x):                                              # (batch, time, numbers) -> (batch, time, 60, size)
        return torch.stack([f(part) for f, part in zip(self.to_features, x.split(self.widths, dim=-1))], dim=2)


class MaskEstimator(nn.Module):
    def __init__(self, size, widths):
        super().__init__()
        self.to_freqs = nn.ModuleList([
            nn.Sequential(nn.Sequential(nn.Linear(size, 4 * size), nn.Tanh(), nn.Linear(4 * size, 4 * size), nn.Tanh(),
                                        nn.Linear(4 * size, 2 * w)),
                          nn.GLU(dim=-1))
            for w in widths])

    def forward(self, x):
        return torch.cat([f(x[:, :, i]) for i, f in enumerate(self.to_freqs)], dim=-1)


class VoiceModel(nn.Module):
    """In: the numbers for every band, shape (batch, time, numbers). Out: the mask, in the same shape."""
    def __init__(self, size=384, depth=6):
        super().__init__()
        widths = [4 * len(b) for b in pitch_bands()]                   # 4 = 2 ears x 2 parts of a complex number
        self.band_split = BandSplit(size, widths)
        self.layers = nn.ModuleList([nn.ModuleList([Transformer(size), Transformer(size)]) for _ in range(depth)])
        self.mask_estimators = nn.ModuleList([MaskEstimator(size, widths)])

    def forward(self, x):
        x = self.band_split(x)
        batch, time, bands, size = x.shape
        for along_time, across_bands in self.layers:
            x = x.transpose(1, 2).reshape(batch * bands, time, size)
            x = along_time(x).view(batch, bands, time, size).transpose(1, 2)
            x = across_bands(x.reshape(batch * time, bands, size)).view(batch, time, bands, size)
        return self.mask_estimators[0](x)
