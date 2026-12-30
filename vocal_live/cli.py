"""The command:   vocal-live my-song.mp3

Read the song, pull out the voice (voice.py), skip the intro (intro.py), make the live version (sound.py), save it.
"""
import argparse
import os
import sys
from pathlib import Path

from .files import Problem, read_audio, write_wav
from .intro import cut_intro
from .loudness import loudness
from .sound import MUSIC, SPEED, make_live
from .voice import get_voice

MODEL_RATE = 44100      # the voice model only understands 44.1 kHz


def read_options(argv):
    ap = argparse.ArgumentParser(prog="vocal-live", description="Turn a song you have into a slow, close, late-night "
                                 "version built around the voice.")
    ap.add_argument("song", type=Path, help="mp3, m4a, mp4, wav, aiff, flac, ogg or opus")
    ap.add_argument("--music", type=float, default=MUSIC, metavar="PERCENT",
                    help="how loud the music is next to the singing: 0 = none, 100 = as loud as the singer "
                         "(default %(default)s)")
    ap.add_argument("--speed", type=float, default=SPEED, help="0.9 = 90%% speed, same pitch (default %(default)s)")
    ap.add_argument("--keep-intro", action="store_true", help="keep the part before the singing starts")
    ap.add_argument("--out", type=Path, help="where to save it (default: next to the song, ending in -live.wav)")
    ap.add_argument("--yes", action="store_true", help="download the voice model without asking")
    args = ap.parse_args(argv)

    if not 0 <= args.music <= 100:
        ap.error("--music must be between 0 and 100")
    if not 0.5 <= args.speed <= 1.5:
        ap.error("--speed must be between 0.5 and 1.5")
    args.out = args.out or args.song.with_name(f"{args.song.stem}-live.wav")
    args.saved_voice = args.song.with_name(f"{args.song.stem}-vocal.wav")
    if args.out.suffix.lower() != ".wav":
        ap.error("--out has to end in .wav, because that's the kind of file it makes")
    place = lambda path: str(path.resolve()).lower()           # to a Mac, SONG.wav and song.wav are the same file
    if place(args.out) in (place(args.song), place(args.saved_voice)):
        ap.error("--out would overwrite the song or its voice; pick another name")
    return ap, args


def read_song(path):
    song, sr = read_audio(path, MODEL_RATE)
    if len(song) < sr:
        raise Problem(f"{path} is shorter than a second")
    if not song.any():
        raise Problem(f"{path} is silent all the way through")
    return song, sr


def check_we_can_save(path):
    """Better to find out now than after minutes of work."""
    folder = path.absolute().parent
    if not folder.is_dir():
        raise Problem(f"there is no folder {folder}")
    if path.is_dir() or path.exists() and not os.access(path, os.W_OK):
        raise Problem(f"can't save {path}: something is in the way. Pick another name with --out.")
    if not os.access(folder, os.W_OK):
        raise Problem(f"can't save in {folder}. Copy the song to a folder you can save in, and run it there.")


def make(args):
    song, sr = read_song(args.song)
    check_we_can_save(args.out)
    if not args.saved_voice.exists():
        check_we_can_save(args.saved_voice)
    voice = get_voice(song, sr, args.saved_voice, args.yes)
    band = song - voice                          # everything that isn't the voice
    if not args.keep_intro:                      # both are cut at the same moment, so they stay lined up
        band, _ = cut_intro(band, voice, sr)
        voice, what_happened = cut_intro(voice, voice, sr)
        print(what_happened)

    y, words = make_live(voice, band, sr, args.speed, args.music)
    write_wav(args.out, y, sr)
    print(describe_echoes([at / args.speed for at in words]))
    print(f"Done: {args.out}\n{len(song) / sr:.1f} s -> {len(y) / sr:.1f} s, {loudness(y, sr):.1f} LUFS")


def describe_echoes(times):
    if not times:
        return "The singer never really stops, so no last word echoes."
    return "Echo on the last word at " + ", ".join(f"{t // 60:.0f}:{t % 60:02.0f}" for t in map(round, times)) + "."


def main(argv=None):
    if sys.platform != "darwin":
        sys.exit("vocal-live only works on a Mac for now: it uses the sound tools built into macOS.")
    ap, args = read_options(argv)
    try:
        make(args)
    except Problem as problem:
        ap.exit(1, f"\nvocal-live: {problem}\n")
    except OSError as problem:                   # disk full, folder locked, and so on
        ap.exit(1, f"\nvocal-live: a file couldn't be read or saved: {problem}\n")
    except RuntimeError as problem:
        if "out of memory" not in str(problem):
            raise
        ap.exit(1, "\nvocal-live: this Mac ran out of memory. Close other apps and try again.\n")
    except KeyboardInterrupt:
        ap.exit(130, "\nStopped. Run the same command to try again; a part-finished download is kept.\n")
