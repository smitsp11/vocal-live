# vocal-live

Turns a song you have into a slow, close, late-night version, right in your Mac's terminal.

It pulls out the singer's voice and builds a new version around it: slower at the same pitch, the voice close to you in a quiet room, the drums turned down, and the music far behind. When the singer really stops, the last word echoes. The instrumental intro is skipped. Your song never leaves your computer.

## Install

**1.** Get [uv](https://docs.astral.sh/uv/), which sets up Python for you. Then open a new Terminal window.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**2.** Get vocal-live.

```bash
uv tool install https://github.com/smitsp11/vocal-live/archive/refs/heads/main.zip
```

## Use

```bash
vocal-live my-song.mp3
```

The first run asks before downloading the voice model (913 MB, once). If the download stops, run the same command to carry on.

Two new files appear next to your song: `my-song-live.wav` is the finished version, and `my-song-vocal.wav` is the voice alone. The voice is reused next time, so trying other settings is much quicker. A new run replaces `my-song-live.wav`, so use `--out` to keep both.

| Option | What it does |
|---|---|
| `--music 50` | How loud the music is next to the singing: 0 is none, 100 is as loud as the singer. Default 28 |
| `--speed 0.9` | 90% speed, same pitch. Default 0.86 |
| `--keep-intro` | Keep the part before the singing starts |
| `--out new.wav` | Where to save it |
| `--yes` | Download the voice model without asking |

## Make it your own

Copy this repo and change the numbers at the top of [`vocal_live/sound.py`](vocal_live/sound.py). They're all in one place, and each says what it does.

| File | What it does |
|---|---|
| `sound.py` | The recipe and its numbers |
| `voice.py`, `separate.py`, `network.py`, `download.py` | Pull the voice out of the song |
| `intro.py` | Skip the instrumental intro |
| `highs.py` | Give the voice back the highs the model took |
| `last_words.py` | Find the last words that echo |
| `drums.py`, `steady.py` | Turn the drums down, hold the music at one level |
| `room.py`, `speed.py`, `tone.py`, `loudness.py` | Rooms and echoes, slowing down, tone and volume |
| `files.py`, `cli.py` | Read and save files, and the command itself |

## Limits

- Needs a Mac with an Apple chip and macOS 14 or later. Only tested on one Mac, with macOS 27.
- Used up to 10 GB of memory in tests. Macs with 8 GB are untested.
- The voice step takes about half the song's length.
- Opens mp3, m4a, mp4, wav, aiff, flac, ogg and opus. Not webm.
- The voice can come out a bit watery where the band covers it, and some cymbals come through with it.
- The echo on last words looks for real stops. Now and then it lands where the singer comes straight back in.
- It expects a song with a fair amount of singing. If someone sings for less than about 5% of it, the intro cut and the music level can be wrong.
- Songs shorter than a second are refused.
- It changes the space and the pace. It can't change how the song was sung.
- Use songs you have the right to use. Sharing a changed version of someone else's song usually needs their permission.

## Credits

- **Voice model:** Mel-Band RoFormer by [Kimberley Jensen](https://huggingface.co/KimberleyJSN/melbandroformer) (MIT). It does the hard part.
- **Model design:** [Wang, Lu and Won](https://arxiv.org/abs/2310.01809).
- **Code the model's layers follow:** [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer) and [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training) (both MIT).

This isn't the first tool to do this: see also [Nyxora](https://github.com/tvman78/Nyxora) and [Lucense](https://github.com/Ethan-Lucent/Lucense).

[MIT licence](LICENSE). Notices for the work above are in [CREDITS.md](CREDITS.md).
