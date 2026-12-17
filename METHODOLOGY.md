English | [中文](METHODOLOGY.zh-CN.md)

# Local Model Config Helper · Methodology

How Local Model Config Helper decides what fits, where every number comes from, and what is assumed. For what the tool
is and how to use it, see the [README](README.md).

## How much memory the GPU can use: about 74%

A Mac's memory is not all usable by the GPU: macOS lets the GPU use only part of it (Metal's
`recommendedMaxWorkingSetSize`, the same limit Ollama uses to decide whether a model fits on the GPU).
**We measured one Mac only:** an M4 with 16 GB, where the limit was 12,713,115,648 bytes = **11.84 GiB,
74%** (2026-12-10). With num_ctx 14,336, the largest Local Model Config Helper predicts for deepseek-r1:14b on that Mac,
the model ran 100% on the GPU. **Other Macs are untested**: for them the website assumes the same 74%
and says so. The real value may be a little higher or lower, especially for 8 GB Macs and very large
ones.

**Windows: not tested.** On a Windows PC the limit is the graphics card's own memory, part of which is used by
Windows, the screen and open apps. We have no Windows PC, so the website uses the same 74% for every card, as a
cautious guess, and labels it "Not tested". Often more is free, so some models that are not listed may still fit.

## Ranking: ours and llmfit's

The website orders models by **our score** and shows llmfit's score and rank beside it for comparison. Our score is made by [`model_rank/`](model_rank/)
(its README has the full method and known limitations): quality from public benchmark results merged
by [whichllm](https://github.com/Andyyyy64/whichllm) (Artificial Analysis and LiveBench; the frozen Open
LLM Leaderboard and Chatbot Arena for older models), with whichllm's quality formula (evidence weights,
model size, the real quantization type of the Ollama download); speed only lowers the score below an
estimated 8 tokens per second; models without benchmark evidence are listed but not scored. Over the
58 Mac configurations it barely agrees with llmfit's order (Spearman rank correlation about 0.07;
`model_rank/output/comparison.md`). The rest of this section is about llmfit.


[llmfit](https://github.com/AlexsJones/llmfit) gives each model a score (quality, estimated speed, fit
and context length) and uses HuggingFace names, the same as our list. Local Model Config Helper uses only the order.
Whether a model fits is always decided by Local Model Config Helper's own formula, and models outside our list are never
shown.

**llmfit is optimistic about a Mac's memory.** It counts all of the memory as usable by the GPU: on a
16 GB M4 it judges fit against 16 GB, although the GPU can use 11.84 GiB (llmfit's own report of the
same Mac reads `gpu_available_gb` 11.84). Its fit score gives full marks up to 70% of that memory, so
models close to the real limit look comfortable to it (a 10 GB model is 62% of 16 GB, but 84% of
11.84 GiB). Local Model Config Helper therefore runs llmfit with each Mac's **GPU-usable** memory (74%), not the whole
memory, and still never uses llmfit's own fit judgement.

The website does not run llmfit. `tools/rank_all_macs.py` runs it once for every Mac configuration and
stores the scores in `data/llmfit_rankings.json`, with the llmfit version and date (see "Updating the
data"). llmfit's own table of Apple memory bandwidths is wrong for several chips, so each run gets a
hardware profile with Apple's figures (`data/mac_hardware/`).

**Each entry is scored with its own runtime.** llmfit chooses the runtime from the computer
it runs on (on macOS: MLX; on Linux: llama.cpp) and does not allow `--force-runtime` together with
`--profile` (llmfit 1.1.22: "--profile cannot be combined with --force-runtime yet"). So the ranking is
made in two parts with the same llmfit version: the 129 llama.cpp entries are scored on Linux, the 13 MLX
entries (Qwen3.5, Gemma 4, Qwen3.8, Qwen4) on a Mac, and the two are merged. With a profile, llmfit takes the
memory bandwidth from the profile on either system.

Current ranking: llmfit 1.1.22, 58 of 58 Mac configurations (both parts 2026-12-16). Never scored by llmfit in any
configuration: Llama 4 Scout and Llama 4 Maverick. Qwen4-35B-A3B is not in
llmfit 1.1.22's built-in catalog: on the Mac its data came from `llmfit update` (HuggingFace), on Linux
from `data/llmfit_custom_models.json` (written from the official config.json). Its score may be low, because its 56.82B parameters include an n-gram table of about 20B. Models without a score are listed after the scored ones, by size. llmfit
sizes models at the best quantization that fits (often Q8_0), not at what `ollama pull` downloads
(usually Q4_K_M), and it ranks small models high; its score is only used for the order.

## The Mac data: `data/mac_hardware/`

Every Apple silicon chip sold in a Mac (M1 to M6, including Pro, Max and Ultra): 23 chip entries, 58
configurations (chip + memory size). Memory sizes and bandwidths come from Apple's Tech Specs pages and
Newsroom, with the page and its wording for every figure; the only exception is M1's bandwidth, which
Apple never published (AnandTech's figure, marked). Details in
[`data/mac_hardware/README.md`](data/mac_hardware/README.md).

## The Windows data: `data/windows_hardware/`

NVIDIA GeForce RTX 30, 40 and 50 (49 card entries, 53 combinations of card and memory) and AMD Radeon RX 6000, 7000
and 9000 (48 entries, 50 combinations), desktop and laptop, with the source of every figure. All AMD bandwidths are
AMD's own; 23 of the NVIDIA ones are NVIDIA's, and for the other 26 the page names the other source. Ollama lists only
some AMD cards for Windows (with ROCm); the others should run through Vulkan, and the page says so. llmfit's scores (`tools/rank_all_windows.py`) and ours (`model_rank/rank_windows.py`) are computed the same
way as for Macs, for the 129 llama.cpp entries only: Ollama uses llama.cpp on these cards. Our speed estimate uses the
efficiency measured on one Mac, so on graphics cards it is untested too.
Published llama.cpp results for RX 7000 and 9000 cards (Llama 2 7B Q4_0, collected by whichllm) work out at about 0.56 to
0.79 against our 0.677. It does not change the order: the slowest ranked model on any AMD card is estimated at 17.5
tokens/s, more than twice the 8 tokens/s below which the score drops. Details in
[`data/windows_hardware/README.md`](data/windows_hardware/README.md).

## The model list: `data/models.json`

A curated list of 142 entries, one per Ollama download: 129 models, 13 of which have both a llama.cpp and an
MLX build and so have two separate entries. It uses llmfit's format and llmfit's model names (HuggingFace names),
but we build it ourselves:

- **Only major publishers**, only official chat / instruct releases. No small one-person
  fine-tunes, no base models, no research-only models.
- **Only models Ollama can download.** Each entry has its Ollama name. llmfit's own Ollama mapping
  is incomplete and partly wrong, so 25 names were added by hand, 2 were corrected and 8 that do
  not exist in Ollama were removed (listed under `removed`).
- **Exact download sizes, not estimates.** Read from the Ollama registry (manifest only), so they
  match `ollama list`.
- **MLX and llama.cpp builds are separate entries**, each with its own size, memory and score. For 13 models
  (Gemma 4, Qwen3.5, Qwen3.8, Qwen4) the default Ollama name downloads the MLX build on Apple Silicon, so the MLX
  entry keeps that name (`qwen3.5:9b`, 7.6 GB) and the llama.cpp entry uses a name that has only the GGUF
  build (`qwen3.5:9b-q4_K_M`, 6.6 GB). Some GGUF downloads also contain a small draft model, which is not
  counted in the memory.
- **KV layout** for each model, read from the GGUF header or the MLX config in the registry.
- **Where a model comes from**, for distilled and fine-tuned models (e.g. `deepseek-r1:8b` is
  DeepSeek-R1-0528 distilled into Qwen3-8B).

Where each field comes from:

| Fields | Source | Checked? |
|---|---|---|
| `download_gb`, `context_length`, and in `ctx`: `runner`, `weights_gib`, `projector_gib`, `native_context`, `kv_layout` | Read by a script from the Ollama registry (the files a Mac downloads) | Read directly, not typed by hand |
| `ctx.measured`, `ctx.mlx_measured` | Our own measurements (one M4, 16 GB) | Raw data in `experiments/` |
| `ollama_name` for 27 models, `ctx.based_on`, `ctx.notes` | Written by hand from ollama.com | Not yet reviewed by a second person |
| `hf_name`, `provider`, `parameter_count` | HuggingFace, for the release Ollama actually serves (which release: from the Ollama file) | Checked on 2026-12-16 with `experiments/models_json_build/verify_models.py` (see below). 3 models have no count on HuggingFace and use Ollama's (`parameter_count_source`) |
| `name`, `family`, `gguf_sources` | llmfit 1.1.22 | Not facts we rely on: `name` only matches llmfit's ranking, `family` only helps search, `gguf_sources` is not used at the moment |

The page shows `hf_name`. Removed on 2026-12-10 because they could not be checked or were wrong:
release date, license, MoE flag, `params_b` (e.g. llmfit gave Llama 3.1 a 2026 release date) and
`use_case` (llmfit's own description; the page now shows llmfit's live text, marked "llmfit:").
**What `verify_models.py` checks, and what it cannot.** It checks that each `hf_name`
exists on HuggingFace (and has not moved), and that HuggingFace's and Ollama's parameter counts differ
by less than 10%. It also checks that Ollama serves the build (MLX or
llama.cpp) and the size given in `data/models.json`. All 142 entries pass (2026-12-16, after the size of
`qwen3.8:27b` was updated: Ollama had replaced its MLX file, 18.2 -> 19.4 GB). For the 13 MLX entries the parameter
count cannot be compared, because their Ollama files do not give one. It cannot tell apart releases of the same size (Phi-3 4k
vs 128k, Llama 3 vs 3.1), and a 10% margin even lets command-r v01 (35B) pass against 08-2024
(32.3B). The parameter check is skipped for the 21 entries with a separate vision part (Ollama counts only the
text part) and is not possible for the 3 models without a HuggingFace count. The 3 corrected releases
(command-r is the 08-2024 release; phi3 and phi3:14b are the 128k releases) were **set by hand** from
the Ollama files (parameter count, 131,072-token context), not found by this check. The first run of
the check did find 6 wrong parameter counts (e.g. llama3.2:1b is 1.24B, not 1.5B).
`context_length` is read from the model file; llmfit's value was wrong for 26 models.

`ctx.checked` is meant to be set to true once an entry has been reviewed by hand; **so far no entry
has been**. `ctx.ruler_effective` is empty for every model.

Known issue: where llmfit's `name` belongs to an older release than the one Ollama serves
(command-r, phi3, phi3:14b), llmfit's score on page 1 is for that older release. Our own score looks results up by `hf_name`
and is not affected.

## How it works

- **Who decides what.** The order comes from our own score (`model_rank/`); llmfit's score is shown beside it for comparison. Neither ranking decides fit. Whether a model fits is decided by
  Local Model Config Helper's own formula, against the GPU-usable memory (about 74% of the Mac's memory).
- **Model details** (size, layers, maximum context) come from `data/models.json`, read from the files
  Ollama serves. Models outside that list (e.g. `hf.co/...`) are not covered.
- **KV cache** is counted layer by layer, the same way as
  [contextwindowvramcalculator.com](https://contextwindowvramcalculator.com/methodology):
  full-attention layers grow with every token, sliding-window layers stop growing at their window,
  and linear / recurrent layers keep a fixed-size state.
  `KV(T) = bytes per value x (FULL x T + SWA x min(T, window))`
- **Fits** means the KV cache fits in 90% of the GPU memory left after the model (weights plus the
  vision part, if any) and a 0.5 GiB runtime allowance.
- **llama.cpp vs MLX.** llama.cpp (GGUF) reserves memory for the whole `num_ctx` when the model loads;
  MLX grows memory with the tokens actually in the conversation, whatever `num_ctx` is.

## Units

Memory figures (GPU limit, model size, KV cache, totals, measured memory) are in **GiB**
(1 GiB = 1024³ bytes = 1.074 GB). Only download sizes are in **GB**, the way `ollama list` shows them.
"16 GB" in a Mac's name is Apple's label for 16 GiB of memory.

## Limitations

- **Memory figures are estimates, checked on two llama.cpp models only** (llama3.2:3b and
  deepseek-r1:14b, num_ctx 2K to 32K, one Mac, one run each), and checked against the size **Ollama
  reports** (`ollama ps`), which is Ollama's own figure, not the true memory used: for deepseek-r1:14b at
  2K it is 7.86 GiB, less than the 8.37 GiB model file. Against that figure, the predicted total was 1% to
  20% higher, mostly because of the fixed 0.5 GiB allowance. Per token, the formula matched while the
  model ran fully on the GPU: 193 vs 192 KiB per token for deepseek-r1:14b from 2K to 8K, 118 vs 112 for
  llama3.2:3b. Growth was faster only after Ollama had moved part of deepseek-r1:14b to the CPU (16K:
  94% GPU, 32K: 73% GPU), so those points do not test the formula. Data: `experiments/calibration/`.
- **Memory is predicted for llama.cpp (GGUF) models only.** For MLX models (measured on gemma4:12b,
  qwen3.5:4b, qwen3.5:9b) memory followed the formula up to about 8K tokens of input. Above 8K it no longer did: qwen3.5 grew 1.2 to 1.3 times faster than the formula, and gemma4:12b jumped in steps of 0.3125 GiB (320 MiB): repeats at the same length sometimes landed on different steps, e.g. 7.90 vs 8.22 GiB at about 9,760 tokens; between the steps it grew about as the formula says. We have not pinned
  down why, so no predicted memory is shown for MLX.
  Page 1 lists an MLX build when the model itself fits and shows the memory we measured ourselves
  (for these three models, from `ctx.mlx_measured`), or "No data". Page 2 shows that measured table.
  The measurements come
  from one M4 with 16 GB and are memory right after the request, not the peak while the input is read;
  the table shows the highest run at each length.
- **q8_0 / q4_0 KV cache figures are not measured.** They follow llama.cpp's storage format (1.0625
  and 0.5625 bytes per value instead of 2 for f16), so the KV cache itself should be right, but whether
  Ollama uses extra memory with these settings (it also needs Flash Attention) has not been tested.
  The website recommends them only when the default f16 does not fit, and always says
  that Ollama must be restarted with these settings: on macOS with `launchctl setenv OLLAMA_FLASH_ATTENTION 1`
  and `launchctl setenv OLLAMA_KV_CACHE_TYPE ...`, then quitting and reopening the Ollama app (Ollama's FAQ),
  not by running `ollama serve` next to the app.
- **Default settings were tested on one model only** (Gemma 4 12B, 16 GB Mac, 2026-12-03): with nothing
  set, the Ollama llama.cpp build used num_ctx 4,096 and refused ~6,900- and ~20,700-token inputs with
  an error; with num_ctx 32,768 it answered all questions correctly; the MLX build answered all of them
  with nothing set. The default may differ with other Ollama versions or Macs: Ollama's documentation now
  chooses it from the GPU memory (under 24 GiB 4K, 24 to 48 GiB 32K, 48 GiB or more 256K;
  [Context length](https://docs.ollama.com/context-length)), while its [FAQ](https://docs.ollama.com/faq)
  still says 4,096. On a Mac with 36 GB or more a default that is too big, not too small, may be the risk;
  page 2 says so for the chosen Mac. Not measured. Data:
  `experiments/week4_runner_defaults_gemma4-12b/`.
- **With MLX models you don't need to worry about num_ctx.** Ollama's MLX engine does not use it
  (measured: a ~4,000-token input sent with num_ctx 2048 was read whole by all three models), and memory
  grows only with the text actually in the conversation. So Local Model Config Helper recommends no num_ctx for them.
  But long inputs still cost memory and time: gemma4:12b took about 7.5 minutes before answering a
  ~32,750-token input, and its memory grew from 7.7 to 9.2 GiB (`experiments/calibration/`); page 2 says so.
- For models with a sliding window whose files do not say which layers use it (Gemma 2/3, gpt-oss,
  Phi, Command A), every layer is counted as full attention, which overestimates memory. Page 1 marks
  these with "≥".
- Local Model Config Helper checks memory, **not answer quality**. A model can fit 128K tokens in memory and still
  answer poorly at that length (see the RULER warning in the [README](README.md)).
- For MLX models only the f16 KV cache is shown: Ollama's KV cache setting has no effect on MLX models
  (measured: with `OLLAMA_KV_CACHE_TYPE` set to q8_0 or q4_0, qwen3.5:9b used exactly the same memory as with f16).
- The vision part of multimodal models is counted as part of the model (Ollama loads it onto the GPU
  too), but the extra memory it uses while reading an image is not.

## Assumptions

The memory figures assume Ollama's default settings. If you changed them, the figures do not apply:

- **`OLLAMA_NUM_PARALLEL=1`** (Ollama's default): one request at a time. With a higher value, Ollama
  keeps a KV cache for each parallel request, so KV memory is multiplied by that number.
- **One model loaded at a time.** A second loaded model takes memory away from the first.
- **KV cache type f16** unless you start Ollama with `OLLAMA_FLASH_ATTENTION=1` and
  `OLLAMA_KV_CACHE_TYPE=q8_0` or `q4_0` (llama.cpp models only; no effect on MLX models, measured).
- **The KV cache only.** The formula counts the KV cache layer by layer. Smaller runtime details are
  not modelled: llama.cpp's compute buffers (which grow with num_ctx), possible rounding of the context
  size, and extra room it may keep for sliding-window layers. These are covered only by the 0.5 GiB
  allowance and the 10% spare, which our calibration shows is not always enough at long contexts.
- **The GPU can use about 74% of the memory**: measured on a 16 GB M4 only (see "How much memory the
  GPU can use"). For other Macs this is an untested suggestion. If you raised the limit yourself
  (`sudo sysctl iogpu.wired_limit_mb=...`), more fits than the website shows.

## Experiments

The raw data and scripts behind every "measured" statement are in [`experiments/`](experiments/),
with a README that lists what each experiment tested, on which model, and its limits.

## Updating the data

The website code does not change when the data changes. Edit the files in `data/`, then:

| What changed | Run |
|---|---|
| A new Mac (`data/mac_hardware/mac_chips.json`) | `python3 data/mac_hardware/build_profiles.py --check data/mac_hardware/llmfit_schema.json`, then the two lines below |
| A new graphics card (`data/windows_hardware/gpu_cards.json`) | `python3 data/windows_hardware/build_profiles.py --check data/mac_hardware/llmfit_schema.json`, then `python3 tools/rank_all_windows.py` on Linux and `python3 rank_windows.py` in `model_rank/`, then the last line |
| New or changed models (`data/models.json`), or a new llmfit version | `python3 tools/rank_all_macs.py` once on Linux and once on a Mac (same llmfit version), then `python3 tools/rank_all_macs.py --merge`; on Linux also `python3 tools/rank_all_windows.py`; then the line below |
| New or changed models, or a newer whichllm benchmark index (our score) | in `model_rank/`: `python3 tools/fetch_quant.py` if models changed, then `python3 rank.py`, `python3 compare.py` and `python3 rank_windows.py` (see [`model_rank/README.md`](model_rank/README.md)), then the line below |
| Always, last | `python3 tools/build_site.py` (copies `data/` into `docs/data/`) |

After a change to the formulas, run `python3 tools/check_calc.py`: it checks that the website's
calculations (`docs/calc.js`) give exactly the same results as the Python formulas (`ctx_planner.py`)
for every Mac configuration, graphics card and model. Commit and push; GitHub Pages updates the website.

