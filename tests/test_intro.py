"""Checks for cutting the instrumental intro. The voice is a buzz made in code and the band is noise."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]

from vocal_live.intro import cut_intro, singing_start
from sounds import SR, fake_voice, noise


def silence(seconds):
    return np.zeros((round(seconds * SR), 2))


def sing(seconds=6):
    return fake_voice(seconds, level=0.3)


def test_long_intro_is_found_and_cut_a_second_before_the_singing():
    vocal = np.vstack([silence(12), sing()])
    assert singing_start(vocal, SR) == pytest.approx(12, abs=0.1)
    y, said = cut_intro(vocal, vocal, SR)
    assert len(y) / SR == pytest.approx(7, abs=0.1) and "11.0 s" in said


@pytest.mark.parametrize("wait", [0, 0.5, 1.8])
def test_singing_that_starts_almost_straight_away_is_left_alone(wait):
    vocal = np.vstack([silence(wait), sing()])
    y, said = cut_intro(vocal, vocal, SR)
    assert np.array_equal(y, vocal) and "nothing was cut" in said


def test_faint_leftovers_in_the_intro_are_not_singing():
    vocal = np.vstack([silence(12), sing()]) + noise(18, 0.002)              # about 35 dB below the voice
    assert singing_start(vocal, SR) == pytest.approx(12, abs=0.1)


@pytest.mark.parametrize("blip", [0.1, 0.4])
def test_a_short_sound_before_the_singing_is_not_singing(blip):
    vocal = np.vstack([silence(4), sing(blip), silence(8 - blip), sing()])
    assert singing_start(vocal, SR) == pytest.approx(12, abs=0.1)


def test_a_quiet_first_verse_is_singing():
    vocal = np.vstack([silence(8), 0.1 * sing(10), sing(10)])                # 20 dB quieter than the chorus
    assert singing_start(vocal, SR) == pytest.approx(8, abs=0.1)


def test_singing_with_gaps_counts_from_its_first_word():
    words = [np.vstack([sing(0.4), silence(0.3)]) for _ in range(8)]
    assert singing_start(np.vstack([silence(9), *words]), SR) == pytest.approx(9, abs=0.1)


def test_no_singing_at_all_cuts_nothing():
    y, said = cut_intro(noise(5), silence(5), SR)
    assert len(y) == 5 * SR and "nothing was cut" in said


def test_it_fades_in_and_the_first_word_is_untouched():
    vocal = np.vstack([silence(12), sing()])
    song = vocal + noise(18, 0.1)
    y, _ = cut_intro(song, vocal, SR)
    late = song[len(song) - len(y):]
    assert abs(y[0]).max() == 0 and np.abs(np.diff(y[:200], axis=0)).max() < 0.02      # no click
    assert np.array_equal(y[SR // 2:], late[SR // 2:])                                # full level well before the voice
