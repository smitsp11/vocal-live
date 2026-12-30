"""Checks for the building blocks, on generated sounds. Run from the repo folder:  python -m pytest -q"""
import sys
from pathlib import Path

import av
import numpy as np
import pytest
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from vocal_live import files, loudness, room, speed, tone as eq
from sounds import (BANDS, SR, band_db, clicks, db, everything_but, fake_voice, middle, noise, pitch, rms, tone)


# ---------- reading and writing files ----------

def test_wav_round_trip_keeps_both_channels(tmp_path):
    x = np.column_stack([tone(440)[:, 0], tone(660)[:, 0]])
    files.write_wav(tmp_path / "a.wav", x, SR)
    y, sr = files.read_audio(tmp_path / "a.wav")
    assert sr == SR and y.shape == x.shape
    assert np.abs(y - x).max() < 2 ** -22          # 24-bit steps


@pytest.mark.parametrize("sr", [44100, 48000])
def test_reads_m4a_at_its_own_rate(tmp_path, sr):
    files.write_wav(tmp_path / "a.wav", tone(440, sr=sr), sr)
    with av.open(str(tmp_path / "a.wav")) as wav, av.open(str(tmp_path / "a.m4a"), "w") as m4a:
        track = m4a.add_stream("aac", rate=sr, layout="stereo", bit_rate=192000)
        for frame in [*wav.decode(audio=0), None]:                     # None = that was the last one
            m4a.mux(track.encode(frame))
    y, got = files.read_audio(tmp_path / "a.m4a")
    assert got == sr and y.shape[1] == 2
    assert pitch(middle(y), sr) == pytest.approx(440, abs=0.1)


def test_mono_file_becomes_two_equal_channels(tmp_path):
    files.write_wav(tmp_path / "m.wav", tone(440)[:, :1], SR)
    y, _ = files.read_audio(tmp_path / "m.wav")
    assert y.shape[1] == 2 and np.array_equal(y[:, 0], y[:, 1])


def test_another_sample_rate_is_converted_cleanly(tmp_path):
    files.write_wav(tmp_path / "a.wav", tone(1000, sr=48000), 48000)
    y, sr = files.read_audio(tmp_path / "a.wav", 44100)
    y = middle(y)[:, 0]
    t = np.arange(len(y)) / sr
    waves = np.column_stack([np.sin(2 * np.pi * 1000 * t), np.cos(2 * np.pi * 1000 * t)])
    left_over = y - waves @ np.linalg.lstsq(waves, y, rcond=None)[0]
    assert sr == 44100 and db(rms(left_over) / rms(y)) < -80


def test_surround_sound_is_refused(tmp_path):
    files.write_wav(tmp_path / "a.wav", np.zeros((SR, 6)), SR)
    with pytest.raises(files.Problem, match="6 channels"):
        files.read_audio(tmp_path / "a.wav")


def test_unreadable_file_gives_a_clear_error(tmp_path):
    (tmp_path / "bad.mp3").write_text("not a song")
    with pytest.raises(files.Problem, match="could not read"):
        files.read_audio(tmp_path / "bad.mp3")


# ---------- slower, same pitch ----------

def test_keep_pitch_length_and_pitch():
    y = speed.slow_keep_pitch(tone(440), 0.9, SR)
    assert len(y) == round(2 * SR / 0.9)
    assert pitch(middle(y)) == pytest.approx(440, abs=0.5)


def test_keep_pitch_leaves_loudness_alone():
    x = fake_voice(); y = speed.slow_keep_pitch(x, 0.9, SR)
    assert abs(db(rms(middle(y)) / rms(middle(x)))) < 0.3


def test_keep_pitch_adds_little_noise_to_a_tone():
    y = speed.slow_keep_pitch(tone(440), 0.9, SR)
    assert everything_but(middle(y), 440) < -40


def test_keep_pitch_does_not_dull_a_voice_like_sound():
    x = fake_voice(4, hz=150); y = speed.slow_keep_pitch(x, 0.9, SR)
    for lo, hi in [(100, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 6000)]:
        assert abs(band_db(middle(y), lo, hi) - band_db(middle(x), lo, hi)) < 1.0, (lo, hi)


def test_keep_pitch_does_not_dull_noise():
    x = noise(8); y = speed.slow_keep_pitch(x, 0.9, SR)
    changes = [band_db(middle(y), *b) - band_db(middle(x), *b) for b in BANDS]
    assert max(changes) - min(changes) < 1.0       # no band falls behind the others


def test_keep_pitch_puts_each_click_once_at_the_right_time():
    times = [0.5, 1.03, 1.61, 2.2, 2.77]
    y = speed.slow_keep_pitch(clicks(times, 3.2), 0.9, SR)
    loud = np.flatnonzero(np.abs(y[:, 0]) > 0.1) / SR
    assert len(loud) == len(times)
    assert np.abs(loud - np.array(times) / 0.9).max() < 0.03


def test_keep_pitch_keeps_left_and_right_locked_together():
    v = fake_voice()[:, 0]
    y = speed.slow_keep_pitch(np.column_stack([v, -0.5 * v]), 0.9, SR)
    assert np.allclose(y[:, 1], -0.5 * y[:, 0], atol=1e-9)


def test_speed_one_changes_nothing():
    x = fake_voice()
    assert np.array_equal(speed.slow_keep_pitch(x, 1.0, SR), x)


# ---------- room ----------

def test_room_fades_by_60_db_in_the_time_we_asked_for():
    h = room.make_room(SR, 1.2, gap_ms=15)
    # Judge the middle pitches. (A gentle filter: a brick-wall cut rings, and the ringing hides the end of the fade.)
    mids = signal.sosfilt(signal.butter(3, [500, 2000], "band", fs=SR, output="sos"), h[:, 0])
    left = np.cumsum(mids[::-1] ** 2)[::-1]                            # energy still to come at each moment
    curve = 10 * np.log10(left / left[0] + 1e-12)
    t5, t35 = np.argmax(curve < -5) / SR, np.argmax(curve < -35) / SR
    assert (t35 - t5) * 2 == pytest.approx(1.2, rel=0.12)


def test_room_highs_fade_faster_than_mids():
    h = room.make_room(SR, 1.5, gap_ms=15)
    early, late = h[int(.05 * SR):int(.25 * SR)], h[int(.55 * SR):int(.75 * SR)]
    drop = lambda lo, hi: band_db(early, lo, hi) - band_db(late, lo, hi)
    assert drop(6000, 12000) > drop(500, 2000) + 5


def test_nothing_comes_back_before_the_first_echo():
    y = room.echo(clicks([0.1], 1.5), SR, seconds=1.0, db=-10, gap_ms=15)
    assert np.abs(y[:round(0.114 * SR)]).max() < 1e-9
    assert np.abs(y[round(0.115 * SR):round(0.13 * SR)]).max() > 0.01
    assert len(y) == round(1.5 * SR)


def test_echo_is_as_loud_as_we_asked_and_different_in_each_ear():
    x = noise(6); y = room.echo(x, SR, seconds=1.0, db=-10, gap_ms=15)
    assert db(rms(middle(y)) / rms(middle(x))) == pytest.approx(-10, abs=1.0)
    assert abs(np.corrcoef(y[:, 0], y[:, 1])[0, 1]) < 0.3


def test_room_does_not_muffle():
    x = noise(8); y = x + room.echo(x, SR, seconds=1.8, db=-8, gap_ms=15)
    for b in BANDS:
        assert -0.5 < band_db(middle(y), *b) - band_db(middle(x), *b) < 2.0, b


# ---------- tone ----------

def test_shelves_move_only_their_own_side():
    level = lambda y, hz: db(rms(middle(y)) / rms(middle(tone(hz))))
    assert level(eq.high_shelf(tone(16000), SR, 6000, 2), 16000) == pytest.approx(2, abs=0.2)
    assert level(eq.high_shelf(tone(500), SR, 6000, 2), 500) == pytest.approx(0, abs=0.1)
    assert level(eq.low_shelf(tone(60), SR, 250, -2), 60) == pytest.approx(-2, abs=0.2)
    assert level(eq.low_shelf(tone(4000), SR, 250, -2), 4000) == pytest.approx(0, abs=0.1)


def test_high_pass_removes_rumble_not_voice():
    level = lambda hz: db(rms(middle(eq.high_pass(tone(hz), SR, 60))) / rms(middle(tone(hz))))
    assert level(20) < -15 and abs(level(200)) < 0.2


# ---------- loudness ----------

def test_loudness_meter_matches_the_standard():
    # ITU-R BS.1770: a full-scale 997 Hz sine in one channel reads -3.01 LUFS.
    x = tone(997, 5, level=1.0); x[:, 1] = 0
    assert loudness.loudness(x, SR) == pytest.approx(-3.01, abs=0.1)
    x = tone(997, 5, level=1.0, sr=48000); x[:, 1] = 0
    assert loudness.loudness(x, 48000) == pytest.approx(-3.01, abs=0.1)


def test_loudness_ignores_long_silences():
    x = tone(997, 5)
    padded = np.vstack([np.zeros_like(x), x, np.zeros_like(x)])
    assert loudness.loudness(padded, SR) == pytest.approx(loudness.loudness(x, SR), abs=0.3)


def test_true_peak_sees_between_the_samples():
    t = np.arange(SR)
    y = np.sin(np.pi / 2 * t + np.pi / 4)                              # samples only reach 0.707, the wave reaches 1
    assert loudness.true_peak(np.column_stack([y, y])) == pytest.approx(1.0, abs=0.05)


def test_level_hits_the_target_when_there_is_room():
    y = loudness.set_level(fake_voice(4, level=0.01), SR, target=-20)
    assert loudness.loudness(y, SR) == pytest.approx(-20, abs=0.1)


def test_level_never_clips_and_only_ever_turns_the_volume():
    x = fake_voice(4, level=0.05) + clicks([1, 2, 3], 4, level=0.9)
    y = loudness.set_level(x, SR, target=-10)
    assert db(loudness.true_peak(y)) <= -0.99
    gain = y[SR, 0] / x[SR, 0]
    assert np.allclose(y, x * gain, atol=1e-9)                         # one gain for the whole song: no squashing


def test_silence_stays_silent():
    y = loudness.set_level(np.zeros((SR, 2)), SR)
    assert not y.any()
