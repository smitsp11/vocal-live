"""Checks for the command, from a song file to a finished file. A stand-in takes the place of the voice model."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from vocal_live import cli, download, files, separate, sound
from vocal_live.loudness import true_peak
from sounds import SR, db, fake_voice, noise


def silence(seconds):
    return np.zeros((round(seconds * SR), 2))


@pytest.fixture
def song(tmp_path):
    """A 3-second song that hasn't been separated yet."""
    files.write_wav(tmp_path / "song.wav", fake_voice(3, level=0.4) + noise(3, 0.05), SR)
    return tmp_path / "song.wav"


@pytest.fixture
def separated(tmp_path):
    """A song with an 8 s intro and one real stop, 16 s in. Its voice is already saved next to it."""
    vocal = np.vstack([silence(8), fake_voice(8), silence(3), fake_voice(8)])
    files.write_exact(tmp_path / "song.wav", vocal + noise(27, 0.05), SR)
    files.write_exact(tmp_path / "song-vocal.wav", vocal, SR)
    return tmp_path / "song.wav"


def use_stand_in(monkeypatch, keep):
    """Skip the real model: every sound is kept at the level `keep`. Returns a list that grows each time it's loaded."""
    loaded = []
    monkeypatch.setattr(download, "get_model", lambda yes: Path("unused"))
    monkeypatch.setattr(separate, "load", lambda path: loaded.append(path) or (lambda spec: keep * torch.ones_like(spec)))
    return loaded


def run(*args):
    cli.main([str(a) for a in args])


def refused(args, capsys, code=1):
    """Run the command, expect it to stop, and return what it said."""
    with pytest.raises(SystemExit) as stop:
        run(*args)
    assert stop.value.code == code
    return capsys.readouterr().err


def length(path):
    x, sr = files.read_audio(path)
    return len(x) / sr


# ---------- song in, finished song out ----------

def test_song_in_finished_song_out(song, monkeypatch, capsys):
    loaded = use_stand_in(monkeypatch, 0.7)
    run(song)
    vocal, done = song.with_name("song-vocal.wav"), song.with_name("song-live.wav")
    x, _ = files.read_audio(song); v, _ = files.read_audio(vocal); y, _ = files.read_audio(done)
    assert np.abs(v - 0.7 * x).max() < 1e-4                                  # saved at its true level, ready to subtract
    assert len(y) == round(len(x) / sound.SPEED) and db(true_peak(y)) <= -0.9

    before = vocal.read_bytes()
    run(song, "--speed", 1, "--out", song.with_name("again.wav"))            # a second try reuses the saved voice
    assert len(loaded) == 1 and "last time" in capsys.readouterr().out
    assert length(song.with_name("again.wav")) == pytest.approx(3, abs=0.01)
    assert vocal.read_bytes() == before


def test_it_cuts_the_intro_and_says_where_the_echoes_are(separated, capsys):
    run(separated)
    said = capsys.readouterr().out
    assert "Cut the first 7.0 s" in said and "0:10" in said                  # (16 - 7) / 0.86 = 10.5 s
    assert length(separated.with_name("song-live.wav")) == pytest.approx(20 / sound.SPEED, abs=0.2)


def test_it_can_keep_the_intro(separated, capsys):
    run(separated, "--keep-intro")
    assert "0:19" in capsys.readouterr().out                                 # 16 / 0.86 = 18.6 s
    assert length(separated.with_name("song-live.wav")) == pytest.approx(27 / sound.SPEED, abs=0.01)


def test_a_read_only_saved_voice_can_still_be_used(separated):
    separated.with_name("song-vocal.wav").chmod(0o400)
    run(separated)
    assert separated.with_name("song-live.wav").exists()


def test_a_song_that_is_all_singing_echoes_no_word(tmp_path, capsys):
    vocal = fake_voice(12)
    files.write_exact(tmp_path / "song.wav", vocal + noise(12, 0.05), SR)
    files.write_exact(tmp_path / "song-vocal.wav", vocal, SR)
    run(tmp_path / "song.wav")
    said = capsys.readouterr().out
    assert "no last word echoes" in said and "nothing was cut" in said


def test_the_command_makes_exactly_what_the_recipe_makes(separated):
    """Voice and band have to be cut at the same moment, and the options have to reach the recipe."""
    run(separated, "--music", 50, "--speed", 0.9)
    song, _ = files.read_audio(separated); vocal, _ = files.read_audio(separated.with_name("song-vocal.wav"))
    after, band = 7 * SR, song - vocal
    fade = np.ones((len(song) - after, 1)); fade[:SR // 2, 0] = 0.5 - 0.5 * np.cos(np.pi * np.arange(SR // 2) / (SR // 2))
    wanted, _ = sound.make_live(vocal[after:] * fade, band[after:] * fade, SR, speed=0.9, music=50)
    assert np.abs(files.read_audio(separated.with_name("song-live.wav"))[0] - wanted).max() < 1e-6


@pytest.mark.parametrize("keep", [0.6, 0.3])
def test_a_voice_the_model_only_partly_caught_can_be_reused(song, keep, monkeypatch, capsys):
    loaded = use_stand_in(monkeypatch, keep)
    run(song)
    run(song)
    assert len(loaded) == 1


def test_a_save_that_was_cut_short_does_not_block_the_next_try(song, monkeypatch, capsys):
    use_stand_in(monkeypatch, 0.7)

    def disk_full(path, x, sr):
        Path(path).write_bytes(b"RIFF, and then the disk was full")
        raise OSError("No space left on device")
    with monkeypatch.context() as broken:
        broken.setattr("vocal_live.voice.write_exact", disk_full)
        assert "No space left" in refused([song], capsys)
    run(song)
    assert song.with_name("song-live.wav").exists()


def test_song_at_another_sample_rate_works(tmp_path, monkeypatch):
    use_stand_in(monkeypatch, 0.7)
    files.write_wav(tmp_path / "song.wav", fake_voice(3, level=0.4, sr=48000), 48000)
    run(tmp_path / "song.wav")
    assert length(tmp_path / "song-live.wav") == pytest.approx(3 / sound.SPEED, abs=0.01)


def test_a_name_with_a_leading_dash_spaces_and_accents(song, monkeypatch):
    use_stand_in(monkeypatch, 0.7)
    monkeypatch.chdir(song.parent)
    song.rename("-été (live).wav")
    run("--", "-été (live).wav")
    assert Path("-été (live)-live.wav").exists()


# ---------- stopping with a plain message ----------

def test_no_download_without_a_yes(song, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(download, "HOME", tmp_path / "models")
    monkeypatch.setattr(download, "fetch", lambda *a: pytest.fail("downloaded without asking"))
    monkeypatch.setattr("sys.stdin.isatty", lambda: True, raising=False)
    monkeypatch.setattr("builtins.input", lambda prompt="": "n")
    with pytest.raises(SystemExit):
        run(song)
    said = "".join(capsys.readouterr())
    assert "913 MB" in said and "MIT" in said

    def ctrl_d(prompt=""):
        raise EOFError
    monkeypatch.setattr("builtins.input", ctrl_d)
    assert "nothing was downloaded" in refused([song], capsys)


def test_a_mistake_in_the_code_is_not_dressed_up_as_a_message(separated, monkeypatch):
    def broken(*a):
        raise ValueError("operands could not be broadcast together")
    monkeypatch.setattr(cli, "make_live", broken)
    with pytest.raises(ValueError):
        run(separated)


def test_songs_we_cannot_use_are_refused_before_any_download_question(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(download, "get_model", lambda yes: pytest.fail("asked too early"))
    (tmp_path / "bad.mp3").write_text("no")
    files.write_exact(tmp_path / "quiet.wav", silence(2), SR)
    files.write_exact(tmp_path / "blip.wav", fake_voice(0.5), SR)
    assert "could not read" in refused([tmp_path / "bad.mp3"], capsys)
    assert "no such file" in refused([tmp_path / "missing.mp3"], capsys)
    assert "silent" in refused([tmp_path / "quiet.wav"], capsys)
    assert "shorter than a second" in refused([tmp_path / "blip.wav"], capsys)


def test_a_song_with_no_singing_is_refused_and_leaves_no_files(song, monkeypatch, capsys):
    use_stand_in(monkeypatch, 1e-5)
    assert "singing" in refused([song], capsys)
    assert [f.name for f in song.parent.iterdir()] == ["song.wav"]


@pytest.mark.parametrize("other", [noise(2), noise(3, seed=5), silence(3), 0.4 * fake_voice(3, hz=220)],
                         ids=["another length", "another song", "silent", "another voice"])
def test_a_saved_voice_from_another_song_is_neither_used_nor_overwritten(song, other, monkeypatch, capsys):
    use_stand_in(monkeypatch, 0.7)
    saved = song.with_name("song-vocal.wav")
    files.write_exact(saved, other, SR)
    before = saved.read_bytes()
    assert "song-vocal.wav" in refused([song], capsys)
    assert saved.read_bytes() == before


def test_a_folder_we_cannot_write_to_is_noticed_before_the_slow_part(song, monkeypatch, capsys):
    monkeypatch.setattr(download, "get_model", lambda yes: pytest.fail("started the slow part"))
    if sys.platform != "win32":                  # Windows doesn't lock folders this way
        song.parent.chmod(0o500)
        try:
            assert "can't save" in refused([song], capsys)
        finally:
            song.parent.chmod(0o700)
    (song.parent / "locked.wav").touch(mode=0o400)
    assert "no folder" in refused([song, "--out", song.parent / "missing" / "x.wav"], capsys)
    assert "can't save" in refused([song, "--out", song.parent / "locked.wav"], capsys)


def test_running_out_of_memory_is_explained(song, monkeypatch, capsys):
    use_stand_in(monkeypatch, 1)

    def full(*a):
        raise RuntimeError("MPS backend out of memory (MPS allocated: 7 GB)")
    monkeypatch.setattr(separate, "isolate", full)
    assert "memory" in refused([song], capsys)


def test_bad_options_are_refused_and_nothing_is_overwritten(separated, capsys):
    vocal = separated.with_name("song-vocal.wav")
    before = separated.read_bytes(), vocal.read_bytes()
    for options, words in [(["--music", 101], "between 0 and 100"), (["--music", -1], "between 0 and 100"),
                           (["--speed", 0.2], "between 0.5 and 1.5"),
                           (["--speed", "nan"], "between 0.5 and 1.5"), (["--music", "nan"], "between 0 and 100"),
                           (["--out", separated.with_name("new.mp3")], ".wav"),
                           (["--out", separated], "overwrite"), (["--out", vocal], "overwrite"),
                           (["--out", separated.with_name("SONG.wav")], "overwrite"),          # the same file on a Mac or Windows
                           (["--out", separated.with_name("song-Vocal.WAV")], "overwrite")]:
        assert words in refused([separated, *options], capsys, code=2)
    assert (separated.read_bytes(), vocal.read_bytes()) == before


# ---------- the repo ----------

@pytest.mark.skipif(not (ROOT / ".git").exists(), reason="this copy isn't a git repo")
def test_no_audio_or_weights_are_tracked_by_git():
    names = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split("\n")
    banned = (".wav", ".mp3", ".m4a", ".aac", ".flac", ".aif", ".aiff", ".ogg", ".opus", ".caf", ".mp4", ".mov",
              ".webm", ".ckpt", ".safetensors", ".pt", ".pth", ".part")
    assert not [n for n in names if n.lower().endswith(banned)]
