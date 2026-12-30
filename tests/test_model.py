"""Checks for the voice model: downloading it, building it, and running a song through it.

The real weights are never used here. The download is tested against a tiny server on this computer, and the separation
steps with a stand-in for the model.
"""
import functools
import hashlib
import http.server
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from vocal_live import download, files, network, separate
from sounds import SR, noise

# ---------- the network fits the published file ----------

INDEX = json.loads((ROOT / "tests" / "model_index.json").read_text())       # names and sizes only, no weights


@pytest.fixture(scope="module")
def net():
    with torch.device("meta"):                                               # shapes without memory
        return network.VoiceModel()


def test_every_part_has_the_published_name_and_size(net):
    ours = {name: list(t.shape) for name, t in net.state_dict().items()}
    assert ours == INDEX


def test_bands_cover_every_pitch():
    bands = network.pitch_bands()
    assert len(bands) == 60
    assert set(np.concatenate(bands)) == set(range(1025))


# ---------- running a song through ----------

@pytest.mark.parametrize("seconds", [0.3, 5, 8, 21.7])
def test_keep_everything_gives_the_song_back(seconds):
    x = noise(seconds)
    y = separate.isolate(x, lambda spec: torch.ones_like(spec))
    assert y.shape == x.shape and np.abs(y - x).max() < 1e-5


def test_pieces_fade_into_each_other():
    """Keep everything in one piece and nothing in the next. A hard join would jump from one to the other in one step."""
    pieces = iter(range(100))
    y = separate.isolate(np.ones((round(21.7 * SR), 2)), lambda spec: (next(pieces) % 2) * torch.ones_like(spec))
    assert y.max() > 0.99 and y.min() < 0.01
    assert np.abs(np.diff(y, axis=0)).max() < 0.001


def test_left_and_right_are_not_swapped():
    x = noise(9); x[:, 1] = 0
    y = separate.isolate(x, lambda spec: torch.ones_like(spec))
    assert np.abs(y[:, 1]).max() < 1e-6 and np.abs(y[:, 0]).max() > 0.1


def test_a_small_real_network_runs_end_to_end():
    torch.manual_seed(0)
    small = network.VoiceModel(size=32, depth=1).eval()
    y = separate.isolate(noise(3), separate.mask_finder(small, "cpu"))
    assert y.shape == (3 * SR, 2) and np.isfinite(y).all() and y.any()


def test_numbers_go_in_and_come_out_in_the_order_the_model_expects():
    """The order is pitch by pitch: left (real, imaginary), then right (real, imaginary)."""
    spec = torch.zeros(2, 1025, 3, dtype=torch.complex64)
    spec[0, 0], spec[1, 0], spec[0, 1] = 1 + 2j, 3 + 4j, 5 + 6j
    seen = []

    class KeepLeftOnly(torch.nn.Module):
        def forward(self, x):
            seen.append(x)
            return torch.tensor([1.0, 0, 0, 0]).repeat(x.shape[-1] // 4).expand(x.shape)

    mask = separate.mask_finder(KeepLeftOnly(), "cpu")(spec)
    assert seen[0][0, 0, :6].tolist() == [1, 2, 3, 4, 5, 6]
    assert (mask[0, 1:] == 1).all() and (mask[1] == 0).all()


# ---------- loading the file safely ----------

def test_a_file_that_hides_code_is_refused_and_not_run(tmp_path):
    marker = tmp_path / "ran"

    class Trap:
        def __reduce__(self):
            return (Path.touch, (marker,))
    torch.save({"weights": Trap()}, tmp_path / "bad.ckpt")
    with pytest.raises(files.Problem, match="isn't a plain weights file"):
        separate.load_weights(tmp_path / "bad.ckpt")
    assert not marker.exists()


def test_the_wrong_weights_are_refused(tmp_path):
    torch.save({"something": torch.zeros(3)}, tmp_path / "other.ckpt")
    with pytest.raises(files.Problem, match="doesn't match"):
        separate.fill(network.VoiceModel(size=32, depth=1), separate.load_weights(tmp_path / "other.ckpt"))


# ---------- download ----------

BODY = np.random.default_rng(0).bytes(300_000)
SHA = hashlib.sha256(BODY).hexdigest()


class Shop(http.server.BaseHTTPRequestHandler):
    """A tiny file server that can carry on from the middle, and remembers what it was asked for."""
    asked, body, status = [], BODY, 200

    def do_GET(self):
        start = int(self.headers.get("Range", "bytes=0-")[6:].split("-")[0])
        Shop.asked.append(start)
        if Shop.status != 200:
            self.send_error(Shop.status); return
        self.send_response(206 if start else 200)
        if start:
            self.send_header("Content-Range", f"bytes {start}-{len(Shop.body) - 1}/{len(Shop.body)}")
        self.send_header("Content-Length", str(len(Shop.body) - start)); self.end_headers()
        self.wfile.write(Shop.body[start:])

    def log_message(self, *a): pass


@pytest.fixture
def shop():
    Shop.asked, Shop.body, Shop.status = [], BODY, 200
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Shop)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield functools.partial(download.fetch, f"http://127.0.0.1:{server.server_port}/m", SHA, len(BODY))
    server.shutdown(); server.server_close()


def test_fresh_download(shop, tmp_path):
    shop(tmp_path / "m.ckpt")
    assert (tmp_path / "m.ckpt").read_bytes() == BODY and list(tmp_path.iterdir()) == [tmp_path / "m.ckpt"]


def test_download_carries_on_from_where_it_stopped(shop, tmp_path):
    (tmp_path / "m.ckpt.part").write_bytes(BODY[:123_456])
    shop(tmp_path / "m.ckpt")
    assert Shop.asked == [123_456] and (tmp_path / "m.ckpt").read_bytes() == BODY


def test_a_finished_but_unchecked_download_is_not_fetched_again(shop, tmp_path):
    (tmp_path / "m.ckpt.part").write_bytes(BODY)
    shop(tmp_path / "m.ckpt")
    assert Shop.asked == [] and (tmp_path / "m.ckpt").exists()


def test_a_damaged_download_is_thrown_away(shop, tmp_path):
    Shop.body = b"x" + BODY[1:]
    with pytest.raises(files.Problem, match="damaged"):
        shop(tmp_path / "m.ckpt")
    assert list(tmp_path.iterdir()) == []


def test_a_failed_download_says_how_to_carry_on(shop, tmp_path):
    Shop.status = 404
    with pytest.raises(files.Problem, match="run the same command again"):
        shop(tmp_path / "m.ckpt")
    assert not (tmp_path / "m.ckpt").exists()


def test_a_full_disk_is_noticed_before_starting(shop, tmp_path, monkeypatch):
    monkeypatch.setattr(download.shutil, "disk_usage", lambda p: (0, 0, 1000))
    with pytest.raises(files.Problem, match="space"):
        shop(tmp_path / "m.ckpt")
    assert Shop.asked == []
