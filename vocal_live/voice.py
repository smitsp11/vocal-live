"""Get the singer's voice out of a song, or reuse the one we saved last time, because separating is slow."""
import numpy as np

from .download import get_model
from .files import Problem, read_audio, write_exact

NO_SINGING = 0.003      # a "voice" 50 dB quieter than the song is only leftovers, not a singer


def get_voice(song, sr, saved, yes, bar):
    """The voice alone, the same length as the song. `saved` is where it's kept for next time."""
    if saved.exists():
        voice, _ = read_audio(saved, sr)
        if not is_from(voice, song):
            raise Problem(f"{saved} is already there but isn't from this song. Move or delete it, then run "
                             f"this again.")
        bar.say(f"Using the voice from last time, {saved} (delete it to separate again)")
        return voice

    voice = separate_voice(song, yes, bar)
    if np.sqrt(np.mean(voice ** 2)) < NO_SINGING * np.sqrt(np.mean(song ** 2)):
        raise Problem("couldn't find any singing in this song")
    unfinished = saved.with_name(saved.name + ".part")
    write_exact(unfinished, voice, sr)           # it gets its real name once it's whole, in case the disk fills up
    unfinished.replace(saved)
    bar.say(f"Saved the voice alone: {saved}")
    return voice


def is_from(voice, song):
    """Is this voice really in this song? Two songs can have the same name.

    Multiply the two sounds moment by moment and add it all up. Unrelated sounds agree as often as they disagree, so
    they add up to about 0. A voice that's in the song adds up to at least about what it makes with itself.
    """
    if len(voice) != len(song):
        return False
    return np.sum(voice * song) > 0.5 * np.sum(voice ** 2)


def separate_voice(song, yes, bar):
    """The slow part: load the model and run the whole song through it."""
    path = get_model(yes)
    bar.at(0.03, "Loading the voice model")
    from . import separate                       # brings in PyTorch, which is slow to start, so only when needed
    return separate.isolate(song, separate.load(path), lambda done: bar.at(0.03 + 0.82 * done, "Pulling out the voice"))
