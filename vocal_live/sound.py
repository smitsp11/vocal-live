"""The sound: the singer close to you late at night, the band far behind.

Every number worth changing is at the top. Change one, run the command again, and listen. To switch an echo off, give it
-100 dB.
"""
import numpy as np

from .drums import turn_down_drums
from .highs import give_back_highs, only_highs
from .last_words import last_words
from .loudness import set_level
from .room import echo
from .speed import slow_keep_pitch
from .steady import hold_steady, singing_level
from .tone import low_shelf

SPEED = 0.86                    # 86% speed, same pitch

# The voice: close, with a quiet room around it the whole time.
VOICE_LOWS_DB = -1.5            # below 250 Hz. Up = warmer, then woolly. Down = thinner
HIGHS_BETWEEN_WORDS = 0.4       # the returned highs drop to 40% when the singer rests, so hi-hats don't stick out
ROOM_DB = -12                   # how loud the room is next to the voice. Up = further away, then blurry
ROOM_SECONDS = 2.8              # how long the room takes to die away
ROOM_GAP_MS = 50                # the wait before it starts, which keeps the words clear

# The echo on top of that room: only on the last word before the singer really stops.
WORD_ECHO_DB = -3               # how loud the echo is next to the word
WORD_ECHO_SECONDS = 3.0         # how long it takes to die away
WORD_ECHO_GAP_MS = 70           # the wait before it starts
LAST_WORD = 0.8                 # seconds of singing before the stop that get the echo, 0.2 or more
SECONDS_PER_ECHO = 9            # at most one echo for every 9 s of song...
ECHOES_APART = 4                # ...and at least 4 s between them

# The music: drums turned down, set back in a soft room, and held at one level so it never crowds the voice.
MUSIC = 28                      # how loud it is, in percent of the singing (28% is 11 dB quieter)
DRUM_CUT = 1.5                  # 0 = leave the drums alone, more = quieter drums
MUSIC_ECHO_DB = -7
MUSIC_ECHO_SECONDS = 3.0
MUSIC_ECHO_GAP_MS = 30
MUSIC_BOOST_DB = 17             # the most a quiet passage is turned up on its way to the level of the singing

FADE_OUT = 3.0                  # seconds at the very end, 0 = none


def make_live(voice, band, sr, speed=SPEED, music=MUSIC):
    """Voice and band -> (the finished song, when each echoed word ends in seconds, before slowing).

    We mix first and slow down last. Then there is only one sound to slow, so voice and band can't drift apart.
    """
    words = last_words(voice, sr, SECONDS_PER_ECHO, ECHOES_APART)
    close = low_shelf(voice, sr, 250, VOICE_LOWS_DB)
    mixed = (close
             + give_back_highs(voice, band, sr, HIGHS_BETWEEN_WORDS)
             + echo(only_near(close, words, sr), sr, WORD_ECHO_SECONDS, WORD_ECHO_DB, WORD_ECHO_GAP_MS)
             + echo(close, sr, ROOM_SECONDS, ROOM_DB, ROOM_GAP_MS)
             + music / 100 * far_away(band, singing_level(close, sr), sr))
    return set_level(fade_out(slow_keep_pitch(mixed, speed, sr), sr), sr), words


def far_away(band, level_db, sr):
    """The band with its drums turned down, in a room, held at one level. Its highs are left out, except in the echo."""
    notes = turn_down_drums(band, sr, DRUM_CUT)
    room = echo(notes, sr, MUSIC_ECHO_SECONDS, MUSIC_ECHO_DB, MUSIC_ECHO_GAP_MS)
    notes = notes - only_highs(notes, sr)        # the voice already got these back
    return hold_steady(notes + room, level_db, sr, MUSIC_BOOST_DB)


def only_near(voice, words, sr):
    """The voice during each last word, and silence everywhere else. It fades in and out, so there's no click."""
    volume = np.zeros(len(voice))
    fade = round(0.12 * sr)
    for at in words:
        start, end = max(0, round((at - LAST_WORD) * sr)), min(len(voice), round((at + 0.1) * sr))
        bump = np.ones(end - start)
        bump[:fade] = np.linspace(0, 1, fade)
        bump[-fade:] = np.linspace(1, 0, fade)
        volume[start:end] = np.maximum(volume[start:end], bump)
    return voice * volume[:, None]


def fade_out(x, sr):
    n = min(round(FADE_OUT * sr), len(x))
    x[len(x) - n:] *= np.linspace(1, 0, n)[:, None]
    return x
