English | [中文](README.zh-CN.md)

# model_rank

Our own ranking of local models for each Mac. It lives in the `model_rank/` folder of Local Model Config
Helper and orders the website's list of models that fit (page 2). It is compared with llmfit's ranking in
`output/comparison.md`. It reads the parent folder's data files and writes its own output (`output/`);
`tools/build_site.py` copies the part the website needs to `docs/data/our_rankings.json`.

## Why not just use llmfit or whichllm?

Each of them has half of what we need.

- **llmfit** ranks for a given computer, but its quality term is its own estimate (from the model's size
  and family), not a benchmark result, and speed gets 15-40 % of the weight, with faster always scoring
  higher. So tiny models rank near the top: on an Apple M4 16 GB, llmfit's top 10 has four models of
  1.5B parameters or less (llama3.2:1b #2, qwen2:1.5b #4). It also counts all of a Mac's memory as
  usable by the GPU and sizes models at a different quantization than Ollama downloads.
- **whichllm** takes quality from real benchmark results (Artificial Analysis, LiveBench, and the
  frozen Open LLM Leaderboard and Chatbot Arena), which is what we want. But its command line does not
  know our list: only 17 of our 142 entries matched a benchmark directly, it first filters models by its
  own judgement of the hardware and adjusts the scores for it, and it does not know the real
  quantization of each Ollama download (for example the mixed NVFP4/MXFP8 MLX builds).

So this ranking takes the part each does well and adds our own:

| Part | From |
|---|---|
| Quality: benchmark results and the quality formula | whichllm (its index and lookup, called on every one of our 142 entries) |
| Whether a model fits | this tool's own memory formula, with the measured 74 % GPU-usable memory |
| Quantization type | read from the Ollama registry for every entry |
| Speed | our own estimate, used only as a floor (below 8 tokens/s); no bonus for being fast |
| Which Macs | all 58 configurations, computed in advance |

It is not yet checked against our own tests (see limitation 5): for now it is better founded, not
proven better.

## Run

```bash
cd model_rank                         # inside the ctx_tool folder
pip install whichllm==0.6.10          # once (or WHICHLLM_SRC=<folder that contains whichllm/>)
python3 tools/fetch_whichllm_index.py # once, needs internet: whichllm's benchmark index -> data/
python3 tools/fetch_quant.py          # needs internet: real quantization types -> data/ollama_quant.json
python3 rank.py                       # -> output/rankings.json
python3 compare.py                    # -> output/comparison.md, output/comparison.json
python3 -m unittest discover tests
```

Needs Python 3.10+. ctx_tool is the parent folder (or `--ctx-tool PATH` / `CTX_TOOL`).

**whichllm's benchmark index is not in git** (it holds third-party benchmark data). The rankings were
made with the index built 2026-12-15T23:12:42Z, file `data/whichllm_index_2026-12-15.json.gz`,
SHA-256 `ce6a24e8fb00d24f2b070e7ac34098524de39b3187d5f43b91bb8e685f65230b` (also in `common.py` and in
`output/rankings.json`). whichllm replaces the index every day at the same address, so
`fetch_whichllm_index.py` usually gets a newer one: it says so, and `rank.py` keeps using the frozen
file name until `common.py` is changed on purpose.

## The score

**our score = quality x speed factor**, for every model with benchmark evidence that fits fully on the GPU of that Mac
(ctx_tool's own fit rule, `ctx_planner.fit_list`: 74 % of memory usable by the GPU, KV cache for at least
4K tokens for llama.cpp models).

### Quality (0-100, the same on every Mac) — `quality.py`

The quality part of whichllm's own formula (whichllm 0.6.10, `engine/ranking_score.py`):

quality = (benchmark x evidence weight + size score) x (1 - quantization penalty) x evidence discount

| part | value |
|---|---|
| benchmark | whichllm's merged general score: Artificial Analysis Intelligence Index and LiveBench averaged on AA's scale; the frozen Open LLM Leaderboard v2 and Chatbot Arena only for models nothing current covers. Looked up with whichllm's own matcher for the HuggingFace name and ctx_tool's GGUF source repos (best evidence wins). |
| no evidence, known base (option B) | 13 entries without benchmark evidence inherit the score of the model the publisher says they were built from (`data/base_models.json`, with sources): e.g. deepseek-r1:8b -> Qwen3-8B, Qwen-VL models -> their Qwen text model, phi4-reasoning -> phi-4, exaone-deep -> EXAONE 3.5. whichllm's "base model" evidence: weight 0.55, discount x0.78. |
| old models (added 2026-12-17) | whichllm lowers scores that come only from a frozen leaderboard by 12 % per generation, down to x0.55, but only for model families it knows. 14 entries of other families, released in 2023 or 2024 (Falcon, EXAONE 3.5, Orca 2, SmolLM2, Mistral Nemo, Command R+), get the same x0.55 from us: `data/old_models.json` |
| evidence weight / discount | direct 0.62 / x1; variant 0.50, base model 0.55, same-line interpolation 0.40 / x0.78; self-reported 0.30 / x0.55; none 0 / x0.55 |
| size score | 4.2 x log2(parameters in B) + 9, at most 35 (total parameters, also for MoE) |
| quantization penalty | whichllm's table for the entry's real type from the Ollama registry (`data/ollama_quant.json`), e.g. Q4_K_M 5 %, Q4_0 6 %, Q8_0 1 %, NVFP4 5 %; inferred from size only when the type is unknown |

Left out on purpose: whichllm's speed bonus, popularity, source-trust and generation bonuses and its
runtime-fit factor.

### Speed factor — `speed.py`

Estimated tok/s = efficiency[runner] x memory bandwidth / bytes read per token.
Bytes read per token = the Ollama download's weights; for mixture-of-experts models x active / total
parameters (active counts from whichllm's index, or `data/moe_active_params.json`).
Efficiency is calibrated on an Apple M4 16 GB (120 GB/s) from 6 measured models
(`data/speed_measurements_m4_16gb.csv`, medians of ctx_tool's week 3 experiments, 100 % GPU):
llama.cpp 0.677 (range 0.495-0.732), MLX 1.455 (range 0.935-1.46).

speed factor = 1 at 8 tok/s or more (no bonus), tok/s / 8 below (linear; changed 2026-12-16 from whichllm's
sqrt(tok/s / 8), which was too mild: on an Apple M4 24 GB, qwen3.8:27b-q4_K_M at an estimated 4.8 tok/s kept
77 % of its quality and ranked #1).

## Results (2026-12-17) — `output/comparison.md`

- 142 Ollama entries (129 different models): benchmark evidence direct 105, base model 13,
  same-line interpolation 11, variant 1, none 12 (entries; not ranked).
- Our ranking and llmfit's barely agree: Spearman rank correlation over 58 Macs mean 0.07
  (min -0.60, max 0.35).
- Apple M4 16 GB (74 ranked, 9 not ranked), llmfit's top 10 -> our rank: deepseek-r1:7b 1 -> 46,
  llama3.2:1b 2 -> 61, deepseek-r1:8b 3 -> 34, qwen2:1.5b 4 -> 66, gemma4:12b 5 -> 1.
  Our top 3: gemma4:12b (MLX and llama.cpp), qwen3.5:9b.
- Qwen 3.5 0.8B is below Gemma 4 12B on every Mac where both fit (110 of 110 pairs).

## Known limitations (to work on together; nothing here is decided yet)

### 1. Frozen leaderboard scores can lift older models (partly fixed 2026-12-17)
- **What we saw:** falcon3:7b had a benchmark of 54.6, higher than gemma4:12b (53.6). It was #3 on the Apple M4
  16 GB and #1 on the 8 GB M1, M2 and M3.
- **Why:** models that only the frozen Open LLM Leaderboard v2 covers get a discount from whichllm by model
  generation, but its list of generations (`data/lineage.py`) has no Falcon family, and unknown families get no
  discount. Qwen2.5-7B, from the same year, went from about 55.6 to 30.6 (x0.55); Falcon3-7B stayed at 54.6.
- **Fix:** the same x0.55 for 14 old entries of such families (`data/old_models.json`). falcon3:7b: benchmark 30.0,
  #25 on the Apple M4 16 GB. #1 on the 8 GB Macs is now qwen3.5:4b.
- **Still open:** x0.55 is whichllm's rule of thumb, not a calibration. The list was made by hand: a new old-family
  model must be added by hand. We do not mark which scores come from a frozen leaderboard.

### 2. The speed estimate is rough (about +-30 %)
- **What we see:** the efficiency back-calculated from 6 measurements varies a lot within a runner:
  llama.cpp 0.495-0.732, MLX 0.935-1.46.
- **Why:** the formula assumes every token reads all weights once. MLX above 1 means the MLX downloads
  hold parts that are not read for every token (vision/audio encoders, per-layer embedding tables).
  Gemma 4 as GGUF is unusually slow (0.495).
- **Effect:** small. Speed only matters near the 8 tok/s floor; fast models get x1 whatever the error.
  Models estimated at about 5-12 tok/s (large models on slower Macs) are the ones affected.
- **Possible fixes:** measure more models (MoE, larger ones, other Macs); count only the weights read
  per token (leave out vision/audio parts).

### 3. Quantization type (fixed 2026-12-16)
- Was inferred from file size (e.g. qwen3.5:4b MLX, really NVFP4, was taken as Q6_K). Now the real type
  comes from the Ollama registry (`tools/fetch_quant.py` -> `data/ollama_quant.json`, 142 of 142 read on
  the Mac on 2026-12-16). 54 of 142 entries changed type; quality changed by at most about 1.5 points.
- MLX builds say their type in one of three places: a `file_type` in Ollama's config (nvfp4, mxfp8);
  an mlx-lm `quantization` block (bits, mode); or an NVIDIA ModelOpt `quantization_config` with a type per
  layer. When both blocks exist, the ModelOpt one is the real one: gemma4:26b, qwen3.5:9b and
  qwen4:35b-a3b say mxfp8 in `quantization`, but their layers are NVFP4 and MXFP8 mixed (e.g. qwen3.5:9b:
  168 NVFP4 + 34 MXFP8 layers), which matches their size (about 0.6-0.8 bytes per weight). Mixed builds
  get whichllm's MLX value (5 %); gemma4 e4b/12b/31b and qwen3.8:27b are NVFP4 throughout.
- whichllm has no 8-bit MX entry: mxfp8 is mapped to FP8 (2 %).

### 4. A base model's score is only a stand-in (option B)
- **What:** 13 entries use the score of the model the publisher says they were built from
  (deepseek-r1:8b -> Qwen3-8B, Qwen-VL -> their Qwen text model, phi4-reasoning -> phi-4, ...).
- **Why it matters:** these models were trained further. Reasoning models are often better at maths
  and worse or more verbose at chat; vision models add image skills and may change text skills.
  The 0.55 weight and x0.78 discount reflect the doubt, but the position is approximate.
  For Qwen3-VL the size pairing (e.g. 2B VL -> Qwen3-1.7B) is ours; the report does not state it per size.
- **Possible fixes:** use the models' own published results where they exist (whichllm treats those
  as weak "self-reported" evidence), or measure them ourselves.

### 5. Not yet checked against our own tests
- **What:** the ranking comes only from public boards and formulas; there is no evidence yet that a
  higher-ranked model really does better in our use.
- **Possible fix:** pick models that run on the M4 16 GB and that the two rankings order very
  differently (e.g. gemma4:12b, qwen3.5:9b, deepseek-r1:7b, llama3.2:3b, qwen2:1.5b), run the same
  question set on all of them, and see whether our order or llmfit's matches the measured order
  (Spearman). ctx_tool's experiments (needle in the middle, RULER) cover only a few models so far.

### Other
- The benchmark data is whichllm's index of 2026-12-15; newer models need a new index file.
- 12 entries have no benchmark data at all and are not ranked (option C).
- Looked up by `hf_name` (the release Ollama serves), not llmfit's `name` (fixed 2026-12-16): llmfit's
  name points to an older release for phi3 / phi3:14b (4k instead of 128k) and command-r (v01 instead
  of 08-2024). phi3 and phi3:14b now use their 128k results; command-r 08-2024 has no benchmark result.

## Files

| file | what |
|---|---|
| `rank.py` | builds output/rankings.json (quality per model, ranking per Mac, speed calibration, input versions) |
| `quality.py`, `speed.py`, `common.py` | the formulas and input handling |
| `compare.py` | our ranking vs llmfit's |
| `tests/` | unit tests of the formulas and checks on the output |
| `data/whichllm_index_2026-12-15.json.gz` | frozen copy of whichllm's daily index (benchmark scores, model data); local only, not in git |
| `data/speed_measurements_m4_16gb.csv` | the speed measurements used for calibration |
| `data/moe_active_params.json` | active parameters for MoE models missing from whichllm's index |
| `data/old_models.json` | old models whichllm does not discount, with the discount we give them |
| `rank_windows.py`, `output/rankings_windows.json` | the same ranking for Windows graphics cards (the website shows it for Windows PCs) |
| `data/base_models.json` | option B: base models (with sources) for models without benchmark evidence |
| `data/ollama_quant.json`, `tools/fetch_quant.py` | real quantization type of each entry, read from the Ollama registry |
| `tools/fetch_whichllm_index.py` | downloads whichllm's benchmark index (not in git) |
| `tools/dump_mlx_config.py` | saves the raw config of MLX builds (used to find the mixed NVFP4/MXFP8 builds) |
| `whichllm_test/` | local scratch, not in git: the first whichllm test (2026-12-16), a copy of whichllm's source, raw MLX configs |
