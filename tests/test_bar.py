"""Checks for the loading bar."""
import io
import re
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vocal_live.bar import Bar


class Screen(io.StringIO):
    def isatty(self):
        return True


def numbers(screen):
    return [int(n) for n in re.findall(r"(\d+)%", screen.getvalue())]


def test_it_starts_fast_slows_down_and_never_goes_back():
    goals, bar = [], Bar(io.StringIO())
    for done in (0, 0.2, 0.45, 0.75, 1):
        bar.at(done, "")
        goals.append(bar.goal)
    assert goals == [0, 50, 75, 90, 99]


def test_it_keeps_moving_while_the_work_is_quiet_and_ends_on_100():
    screen = Screen()
    with Bar(screen) as bar:
        bar.at(1, "Working")
        time.sleep(0.6)
    seen = numbers(screen)
    assert len(seen) >= 4 and seen == sorted(seen)
    assert seen[-1] == 100 and max(seen[:-1]) < 100


def test_it_never_says_100_when_something_goes_wrong():
    screen = Screen()
    with pytest.raises(ValueError):
        with Bar(screen) as bar:
            bar.at(1, "Working")
            time.sleep(0.3)
            raise ValueError
    assert 100 not in numbers(screen) and not bar.thread.is_alive()


def test_only_plain_lines_when_nobody_is_watching():
    out = io.StringIO()
    with Bar(out) as bar:
        bar.at(0.5, "Working")
        bar.say("hello")
    assert out.getvalue() == "hello\n"
