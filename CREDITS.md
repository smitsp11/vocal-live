# Credits and licences

## The voice model (downloaded on first run, not in this repo)
Mel-Band RoFormer weights by Kimberley Jensen, from [KimberleyJSN/melbandroformer](https://huggingface.co/KimberleyJSN/melbandroformer), marked MIT.

## The model's design
Ju-Chiang Wang, Wei-Tsung Lu and Minz Won, [Mel-Band RoFormer for Music Source Separation](https://arxiv.org/abs/2310.01809).

## Code we followed
`vocal_live/network.py` and `vocal_live/separate.py` were rewritten in plain PyTorch, following these MIT-licensed projects:

- [lucidrains/BS-RoFormer](https://github.com/lucidrains/BS-RoFormer): Copyright (c) 2023 Phil Wang
- [lucidrains/rotary-embedding-torch](https://github.com/lucidrains/rotary-embedding-torch): Copyright (c) 2021 Phil Wang
- [ZFTurbo/Music-Source-Separation-Training](https://github.com/ZFTurbo/Music-Source-Separation-Training): Copyright (c) 2024 Roman Solovyev (ZFTurbo)

> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

## Installed alongside it
[PyAV](https://github.com/PyAV-Org/PyAV) (BSD-3-Clause), [NumPy](https://numpy.org) and [SciPy](https://scipy.org) (BSD-3-Clause) and [PyTorch](https://pytorch.org) (BSD-style).
