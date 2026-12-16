# Third-party notices

Local Model Config Helper includes material from the projects below. Their licenses apply to that material.

## llmfit

https://github.com/AlexsJones/llmfit

Used in this repository:

- `data/mac_hardware/llmfit_schema.json`: a copy of llmfit's `llmfit-core/data/hardware/schema.json`
  (hardware profile schema), used to validate the profiles in `data/mac_hardware/llmfit_profiles/`.
- `data/models.json`: the fields `name`, `family` and `gguf_sources` come from llmfit's model catalog
  (llmfit 1.1.22).
- `data/llmfit_rankings*.json`: scores produced by running llmfit 1.1.22.

llmfit is under the MIT License:

```
MIT License

Copyright (c) 2026 Alex Jones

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

## whichllm

https://github.com/Andyyyy64/whichllm

Used in this repository (`model_rank/`, our own ranking; the website shows its result in
`docs/data/our_rankings.json`):

- `model_rank/quality.py`: the quality part of whichllm 0.6.10's scoring formula
  (`engine/ranking_score.py`, `_compute_quality_score`): evidence weights and discounts, the size score
  and its cap, and whichllm's quantization penalty table (read from the installed whichllm at run time).
- whichllm's benchmark lookup code (`models/benchmark_lookup.py`, `models/benchmark_index.py`) is called
  from the installed whichllm package at run time; it is not copied into this repository.
- whichllm's daily benchmark index (built 2026-12-15) is used to make the ranking but is not included in
  this repository. Its scores come from Artificial Analysis (https://artificialanalysis.ai/), LiveBench
  (https://livebench.ai/), the Open LLM Leaderboard v2 and Chatbot Arena, merged by whichllm; the
  scores in `model_rank/output/` and `docs/data/our_rankings.json` are derived from them.

whichllm is under the MIT License:

```
MIT License

Copyright (c) 2026 Andyyyy64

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
