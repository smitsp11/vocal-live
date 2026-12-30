"""Fetch the voice model once, safely.

Uses curl, which comes with macOS, Windows and most Linux systems: it shows progress and can carry on after a dropped connection. The file only gets its
real name after its checksum matches, so a half or damaged download can never be used by mistake.
"""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

from .files import Problem

HOME = Path.home() / ".cache" / "vocal-live"
# One exact version of the file, so what we tested is what you get.
URL = ("https://huggingface.co/KimberleyJSN/melbandroformer/resolve/"
       "ac9b0614ab3cd7f77219e18ba494dfd93956c348/MelBandRoformer.ckpt")
SHA256 = "87201f4d31afb5bc79993230fc49446918425574db48c01c405e44f365c7559e"
SIZE = 913_106_900


def fetch(url, sha256, size, dest):
    part = dest.with_name(dest.name + ".part")
    dest.parent.mkdir(parents=True, exist_ok=True)
    have = part.stat().st_size if part.exists() else 0
    if have > size:                              # can't be ours: start again
        part.unlink()
        have = 0
    if shutil.disk_usage(dest.parent)[2] < size - have:
        raise Problem(f"not enough free disk space: the model needs {(size - have) / 1e6:.0f} MB more")

    if have < size:
        if not shutil.which("curl"):
            raise Problem("the download needs curl. Install it, then run the same command again.")
        done = subprocess.run(["curl", "--fail", "--location", "--retry", "3", "--progress-bar",
                               "--continue-at", "-", "--output", str(part), url])
        if done.returncode != 0:
            raise Problem("the download stopped. Check your internet, then run the same command again: "
                               "it carries on from where it got to.")

    with open(part, "rb") as f:
        found = hashlib.file_digest(f, "sha256").hexdigest()
    if found != sha256:
        part.unlink()
        raise Problem("the downloaded file was damaged, so it was deleted. Run the same command again.")
    part.rename(dest)


def get_model(yes):
    """The path of the model file, downloading it first if needed and if the person agrees."""
    path = HOME / f"MelBandRoformer-{SHA256[:8]}.ckpt"
    if path.exists():
        return path
    print(f"The first run needs a voice model: {SIZE / 1e6:.0f} MB, downloaded once.\n"
          f"  Made by Kimberley Jensen, MIT licence, from huggingface.co/KimberleyJSN/melbandroformer\n"
          f"  Kept in {HOME}", flush=True)
    if not yes:
        if not sys.stdin.isatty():
            raise Problem("add --yes to allow the download")
        try:
            answer = input("Download it now? [y/N] ")
        except EOFError:                         # Ctrl-D
            answer = ""
        if answer.strip().lower() not in ("y", "yes"):
            raise Problem("nothing was downloaded")
    fetch(URL, SHA256, SIZE, path)
    return path
