## Third-party notices

The proof system implemented in `nd_sandbox/logic` and described in
`docs/rules.md` is the propositional fragment of the natural deduction
system of *The Logic Manual* (Volker Halbach, Oxford University Press,
2010), used as a specification. The exercise statements under
`data/halbach/` are sequents from that book's published exercise sets; no
solution text is reproduced.

Notices for adapted code are added in the commit that adapts it.

`nd_sandbox/model/gpt.py` is adapted from `model.py` of nanoGPT at commit
`3adf61e`, `nd_sandbox/model/sft.py` from its `train.py`, and the configs
under `configs/` from its `config/train_shakespeare_char.py`; nanoGPT
carries this notice:

```
MIT License

Copyright (c) 2022 Andrej Karpathy

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
