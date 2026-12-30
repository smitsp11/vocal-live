"""Checks for the sound itself. The voice is a buzz made in code, and the band is noise, tones and drum hits."""
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from vocal_live import drums, sound
from vocal_live.highs import give_back_highs, only_highs
from vocal_live.last_words import last_words
from vocal_live.loudness import loudness, true_peak
from vocal_live.steady import hold_steady, singing_level
from sounds import SR, band_db, db, fake_voice, noise, rms, tone


def sing(*parts):
    """sing((10, 0), (3, None), (5, -12)): 10 s of loud singing, 3 s of silence, 5 s that is 12 dB quieter."""
    return np.vstack([np.zeros((round(s * SR), 2)) if level is None else 10 ** (level / 20) * fake_voice(s)
                      for s, level in parts])


def seconds(x, start, end):
    return x[round(start * SR):round(end * SR)]


# ---------- last words ----------

def find(voice):
    return last_words(voice, SR, seconds_per_echo=9, seconds_apart=4)


def test_a_loud_line_that_stops_is_found():
    assert find(sing((10, 0), (3, None), (10, 0))) == pytest.approx([10], abs=0.1)


def test_a_quiet_verse_has_line_ends_of_its_own():
    voice = sing((20, 0), (12, -20), (1, None), (12, -20))                   # its stop is far below the loud part
    assert any(abs(at - 32) < 0.1 for at in find(voice))


@pytest.mark.parametrize("voice", [sing((30, 0)), sing((30, None)), noise(30, 0.05)], ids=["steady", "silence", "noise"])
def test_nothing_is_found_where_nothing_stops(voice):
    assert find(voice) == []


@pytest.mark.parametrize("quieter", [-8, -12, -15])
def test_carrying_on_quietly_is_not_a_stop(quieter):
    assert find(sing((15, 0), (15, quieter), (15, 0))) == []


def test_a_gap_inside_a_word_is_not_a_stop():
    assert find(sing((10, 0), (0.15, None), (10, 0))) == []


def test_echoes_keep_their_distance_and_the_best_stops_win():
    voice = sing(*[(2, 0), (0.4, None)] * 10, (6, 0), (2, None), (6, 0))
    found = find(voice)
    assert found == sorted(found) and np.diff(found).min() >= 4
    assert len(found) <= len(voice) / SR / 9 + 1
    assert any(abs(at - 30) < 0.1 for at in found)                           # the longest stop is always in


# ---------- drums ----------

def drum_hits(length, every=0.5):
    """A burst of noise that dies away in a few hundredths of a second, like a snare."""
    t = np.arange(round(length * SR)) / SR
    return noise(length, 0.5) * np.exp(-(t % every) / 0.02)[:, None]


def test_drum_hits_drop_much_more_than_held_notes():
    held, hits = tone(220, 6, 0.1) + tone(880, 6, 0.1), drum_hits(6)
    change = lambda x: db(rms(drums.turn_down_drums(x, SR, 1.5)[SR:-SR]) / rms(x[SR:-SR]))
    assert change(held) > -1
    assert change(hits) < -6


def test_a_note_survives_drums_played_on_top_of_it():
    note = tone(440, 6, 0.3)
    y = drums.turn_down_drums(note + drum_hits(6), SR, 1.5)[SR:-SR]
    kept = np.sum(y * note[SR:-SR]) / np.sum(note[SR:-SR] ** 2)
    assert 0.8 < kept < 1.05
    assert rms(y - kept * note[SR:-SR]) < 0.6 * rms(drum_hits(6)[SR:-SR])


def test_working_in_stretches_changes_nothing(monkeypatch):
    x = noise(30, 0.05) + tone(330, 30, 0.2) + drum_hits(30)                 # longer than one stretch
    assert drums.turn_down_drums(x, SR, 0) is x                              # 0 = leave the drums alone
    in_stretches = drums.turn_down_drums(x, SR, 1.5)
    monkeypatch.setattr(drums, "STRETCH", 10 ** 6)
    assert np.abs(in_stretches - drums.turn_down_drums(x, SR, 1.5)).max() < 1e-9


# ---------- the highs the voice model took ----------

def test_highs_missing_from_the_voice_come_back():
    whole = fake_voice(6, level=0.3) + 0.1 * only_highs(noise(6, 0.3), SR)
    dull = whole - only_highs(whole, SR)                                     # what the model hands us
    fixed = dull + give_back_highs(dull, whole - dull, SR, between_words=0.4)
    top = lambda x: band_db(seconds(x, 1, 5), 6000, 15000)
    assert top(dull) < top(whole) - 20
    assert top(fixed) == pytest.approx(top(whole), abs=0.5)


def test_highs_drop_back_when_the_singer_rests():
    voice, band = sing((4, 0), (4, None)), noise(8, 0.1)
    given = give_back_highs(voice, band, SR, between_words=0.4)
    fall = db(rms(seconds(given, 5, 7)) / rms(seconds(given, 1, 3)))
    assert fall == pytest.approx(db(0.4), abs=0.3)
    assert band_db(given, 100, 1000) < band_db(band, 100, 1000) - 40         # and nothing low comes with them


# ---------- steady music ----------

def test_music_ends_up_at_one_level():
    music = np.vstack([noise(20, 0.2), noise(20, 0.03), noise(20, 0.1)])     # 16 dB between its parts
    y = hold_steady(music, -20, SR, max_boost_db=17)
    for start in (7, 27, 47):                                                # away from the changes
        assert db(rms(seconds(y, start, start + 6))) == pytest.approx(-20, abs=0.5)


def test_beats_keep_their_punch():
    music = noise(12, 0.02) + drum_hits(12)
    y = hold_steady(music, -20, SR, max_boost_db=17)
    punch = lambda x: np.abs(seconds(x, 4, 8)).max() / rms(seconds(x, 4, 8))
    assert punch(y) == pytest.approx(punch(music), rel=0.02)


def test_a_nearly_silent_break_is_not_blown_up():
    y = hold_steady(np.vstack([noise(10, 0.1), noise(10, 1e-5)]), -20, SR, max_boost_db=17)
    assert db(rms(seconds(y, 15, 19)) / 1e-5) < 17.5


def test_singing_level_ignores_the_rests():
    assert singing_level(sing((5, 0), (10, None), (5, 0)), SR) == pytest.approx(db(rms(sing((5, 0)))), abs=0.3)


# ---------- everything together ----------

def make(voice, band, **options):
    return sound.make_live(voice, band, SR, **options)


def voice_as_mixed(voice):
    return sound.low_shelf(voice, SR, 250, sound.VOICE_LOWS_DB)


def test_the_voice_is_always_in_a_quiet_room(monkeypatch):
    monkeypatch.setattr(sound, "WORD_ECHO_DB", -100)
    voice = sing((1, None), (10, 0), (5, None), (4, 0))
    x = voice_as_mixed(voice)
    y, _ = make(voice, np.zeros_like(voice), speed=1)
    first = slice(round(1.005 * SR), round(1.045 * SR))                      # singing has begun, its room hasn't come back yet
    y *= np.sum(y[first] * x[first]) / np.sum(y[first] ** 2)                 # undo the final volume
    room = y - x
    assert db(rms(room[first]) / rms(x[first])) < -60
    assert db(np.sqrt(np.sum(seconds(room, 1, 15.9) ** 2) / np.sum(seconds(x, 1, 15.9) ** 2))) == pytest.approx(-12, abs=1)
    assert db(rms(seconds(room, 4, 5)) / rms(seconds(room, 9, 10))) == pytest.approx(0, abs=1)    # steady, not only on last words
    assert db(rms(seconds(room, 12.4, 12.6)) / rms(seconds(room, 11.0, 11.2))) == pytest.approx(-30, abs=5)   # 2.8 s to fade 60 dB


def test_only_the_last_word_gets_an_echo(monkeypatch):
    monkeypatch.setattr(sound, "ROOM_DB", -100)
    voice = sing((10, 0), (5, None), (10, 0))
    y, words = make(voice, np.zeros_like(voice), speed=1)
    assert words == pytest.approx([10], abs=0.1)
    assert db(rms(seconds(y, 10.3, 10.8)) / rms(seconds(y, 2, 8))) > -25      # it rings on after the last word
    steady = sing((25, 0))
    y, words = make(steady, np.zeros_like(steady), speed=1)
    voice_alone = voice_as_mixed(steady)
    ratio = seconds(y, 1, 20) / np.where(voice_alone == 0, 1, voice_alone)[SR:20 * SR]
    assert words == [] and np.median(ratio) == pytest.approx(ratio.mean(), rel=1e-3)     # only the volume changed


def test_the_echo_comes_and_goes_without_a_click():
    hum, n = tone(200, 20, 0.3), SR // 10
    hum[8 * SR - n:8 * SR] *= np.linspace(1, 0, n)[:, None]
    hum[8 * SR:11 * SR] = 0
    hum[11 * SR:11 * SR + n] *= np.linspace(0, 1, n)[:, None]
    y, words = make(hum, np.zeros_like(hum), speed=1)
    assert len(words) == 1
    highs = signal.sosfilt(signal.butter(6, 5000, "high", fs=SR, output="sos"), y, axis=0)
    assert db(np.abs(seconds(highs, 1, 16)).max() / np.abs(y).max()) < -60   # a click would show up here


@pytest.mark.parametrize("percent", [100, 28, 0])
def test_music_is_as_loud_as_we_asked(percent, monkeypatch):
    monkeypatch.setattr(sound, "ROOM_DB", -100)                              # measured against the voice alone
    voice = sing((20, 0))
    band = tone(225, 20, 0.02)                                               # held, and between two pitches of the voice
    loud, _ = make(voice, band, music=percent, speed=1)
    none, _ = make(voice, band, music=0, speed=1)
    scale = np.sum(loud * none) / np.sum(none ** 2)                          # both were set to one loudness at the end
    under = rms(seconds(loud - scale * none, 5, 15)) / rms(seconds(scale * none, 5, 15))
    assert under == pytest.approx(percent / 100, rel=0.1, abs=0.001)


def test_the_recipe_gives_the_highs_back_in_time():
    voice = fake_voice(12, level=0.3)
    taken = 0.3 * only_highs(noise(12, 0.1), SR)
    y, _ = make(voice, taken, music=0, speed=1)
    y, taken = only_highs(y, SR)[2 * SR:8 * SR], taken[2 * SR:8 * SR]
    plain = only_highs(make(voice, 0 * taken[:1].repeat(len(voice), axis=0), music=0, speed=1)[0], SR)[2 * SR:8 * SR]
    match = signal.correlate((y - plain)[:, 0], taken[:, 0], method="fft")
    assert abs(np.argmax(match) - (len(taken) - 1)) <= 1                     # not even one sample late
    assert match.max() / np.sqrt(np.sum((y - plain)[:, 0] ** 2) * np.sum(taken[:, 0] ** 2)) > 0.9


def test_the_recipe_turns_drums_down_and_keeps_the_highs_out_of_the_music():
    note, hits = tone(225, 10, 0.1), drum_hits(10)
    y = seconds(sound.far_away(note + hits, -20, SR), 3, 7)
    before = seconds(note + hits, 3, 7)
    assert band_db(y, 1000, 4000) - band_db(y, 215, 235) < band_db(before, 1000, 4000) - band_db(before, 215, 235) - 6
    held_high = seconds(sound.far_away(note + tone(9000, 10, 0.1), -20, SR), 3, 7)
    assert band_db(held_high, 8900, 9100) < band_db(held_high, 215, 235) - 6


def test_the_word_echo_is_as_loud_as_we_asked(monkeypatch):
    monkeypatch.setattr(sound, "ROOM_DB", -100)
    voice = sing((10, 0), (5, None), (10, 0))
    x = voice_as_mixed(voice)
    y, _ = make(voice, np.zeros_like(voice), speed=1)
    y *= np.sum(seconds(y, 1, 8) * seconds(x, 1, 8)) / np.sum(seconds(y, 1, 8) ** 2)     # undo the final volume
    word, rest = seconds(x, 9.2, 10), seconds(y - x, 9.2, 15)
    assert db(np.sqrt(np.sum(rest ** 2) / np.sum(word ** 2))) == pytest.approx(sound.WORD_ECHO_DB, abs=1.5)


@pytest.mark.parametrize("number, value", [("FADE_OUT", 0), ("DRUM_CUT", 0), ("ROOM_DB", -100), ("WORD_ECHO_DB", -100), ("MUSIC_ECHO_DB", -100)])
def test_parts_of_the_recipe_can_be_switched_off(number, value, monkeypatch):
    monkeypatch.setattr(sound, number, value)
    y, _ = make(sing((6, 0), (1, None), (3, 0)), drum_hits(10))
    assert np.isfinite(y).all() and loudness(y, SR) > -30


def test_nothing_clips_and_the_end_is_silent():
    voice = sing((10, 0), (2, None), (8, 0))
    y, _ = make(3 * voice, 3 * (noise(20, 0.3) + drum_hits(20)))
    assert len(y) == round(len(voice) / sound.SPEED)
    assert db(true_peak(y)) <= -0.9
    assert np.abs(y[-1]).max() < 1e-6                                        # it fades out, so it can't end with a click


def test_voice_and_band_stay_in_time_when_slowed():
    # Voice = low beeps, band = high beeps, starting at the same moments. Slow them, then compare their starts.
    t = np.arange(8 * SR) / SR
    beat = np.zeros(len(t))
    for start in (0.9, 1.63, 2.21, 3.02, 3.7, 4.4):
        beat[int(start * SR):int((start + 0.15) * SR)] = 1
    both = lambda y: np.column_stack([y, y])
    y, _ = make(both(0.4 * beat * np.sin(2 * np.pi * 400 * t)), both(0.4 * beat * np.sin(2 * np.pi * 6000 * t)))

    def outline(lo, hi):
        part = signal.sosfiltfilt(signal.butter(3, [lo, hi], "band", fs=SR, output="sos"), y[:, 0])
        return signal.sosfiltfilt(signal.butter(2, 60, fs=SR, output="sos"), np.abs(part))
    low, high = outline(200, 900), outline(5000, 7000)
    lag = np.argmax(signal.correlate(low, high, method="fft")) - (len(high) - 1)
    assert abs(lag) / SR < 0.005                                             # too small to hear as late


@pytest.mark.parametrize("length", [1, 2.5, 7])
def test_short_songs_work(length):
    y, _ = make(sing((length, 0)), noise(length, 0.1)[:round(length * SR)])
    assert np.isfinite(y).all() and len(y) == round(round(length * SR) / sound.SPEED)
    assert loudness(y, SR) > -30


def test_a_voice_with_no_band_and_a_band_with_no_voice_give_numbers():
    for voice, band in ((sing((5, 0)), np.zeros((5 * SR, 2))), (np.zeros((5 * SR, 2)), noise(5, 0.1))):
        assert np.isfinite(make(voice, band)[0]).all()
