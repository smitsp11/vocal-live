"""The loading bar.

It starts fast and slows down near the end, because people are likelier to stay when the start moves quickly. So the
number is a feeling, not a measurement. Two things are always true: it only moves up to where the work has got to on the
curve below, and it only says 100% when the work is finished.
"""
import sys
import threading

import numpy as np

WORK = [0, 0.20, 0.45, 0.75, 1]      # when this much of the work is done...
SHOWN = [0, 50, 75, 90, 99]          # ...the bar says this
WIDTH = 30
SPINNER = "|/-\\"                    # turns the whole time, so a slow computer never looks stuck


class Bar:
    """Use it as `with Bar() as bar:`. It appears at the first bar.at(...), and stays away if nobody is watching."""

    def __init__(self, out=None):
        self.out = out or sys.stdout
        self.label, self.goal, self.shown, self.turns = "", 0, 0, 0
        self.lock, self.stop = threading.Lock(), threading.Event()
        self.thread = None

    def at(self, done, label):
        """`done` is how much of the work is finished, 0 to 1."""
        with self.lock:
            self.goal, self.label = float(np.interp(done, WORK, SHOWN)), label
        if self.thread is None and self.out.isatty():
            self.thread = threading.Thread(target=self.keep_moving, daemon=True)
            self.thread.start()

    def say(self, words):
        """Print a normal line without breaking the bar."""
        with self.lock:
            print("\r" + words.ljust(79) if self.thread else words, file=self.out, flush=True)

    def keep_moving(self):
        while not self.stop.wait(0.1):
            with self.lock:
                self.shown += 0.04 * (self.goal - self.shown)          # glide there instead of jumping
                self.turns += 1
                self.draw(SPINNER[self.turns % 4])

    def draw(self, end):
        full = round(WIDTH * self.shown / 100)
        line = f"{'█' * full}{'░' * (WIDTH - full)} {int(self.shown):3d}%  {self.label} {end}"
        print("\r" + line.ljust(79), end="", file=self.out, flush=True)

    def __enter__(self):
        return self

    def __exit__(self, problem, *_):
        if self.thread is None:
            return
        self.stop.set()
        self.thread.join()
        if problem is None:
            self.shown, self.label = 100, "Finished"
            self.draw("")
        print(file=self.out, flush=True)
