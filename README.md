# ctx_tool

**Find a local model that fits your Mac, then set the right context length for it.**

Local models are often run with a context length that is either too small (Ollama's default for
llama.cpp models is 4,096 tokens, and in our test it refused longer inputs with an error) or far too
large (wasted memory, slow answers, and part of the model pushed onto the CPU). ctx_tool shows you
which models fit your Mac and what each context length really costs, so you can pick one that is big
enough for your task and no bigger.

**It is a website: nothing to install, and nothing is read from your computer.** You choose your Mac
(chip and memory); everything else comes from our data files.

> **Don't just set num_ctx to 128K.** A model's advertised context length is not what it can really
> use. NVIDIA's [RULER benchmark](https://github.com/NVIDIA/RULER) tests models with synthetic tasks
> (such as finding facts in long text) and calls the longest length where a model still scores above
> 85.6% (Llama-2-7B's score at 4K) its *effective length*. In its results table (checked 2026-12-10,
> tested up to 128K), 6 of the 44 models reach their advertised length, 5 cannot be judged because they
> are advertised beyond 128K and pass at 128K, and **33 fall short**. For example **InternLM2.5 7B** is
> advertised at 1M tokens but its effective length is **4K**, and **Llama 3.1 8B** is advertised at 128K
> with an effective length of **32K**. (These two were added to the table after the
> [RULER paper](https://arxiv.org/abs/2404.06654).) Synthetic tasks are not your task, but a huge setting
> also costs memory and makes every answer slower. Set num_ctx just big enough for your task.

## The two pages

**Page 1 · Find a model**

1. **Your Mac**: choose the chip and the memory size (Apple menu › About This Mac shows both). The page
   shows the memory, how much of it the GPU can use (about 74%, see below) and the memory bandwidth,
   each with its source.
2. **Models that fit this Mac**: models from major publishers (Qwen, Llama, Gemma, DeepSeek, Mistral,
   Phi, gpt-oss, Granite and others) that fit fully on this Mac's GPU with at least 4K tokens of
   context, ranked by [llmfit](https://github.com/AlexsJones/llmfit) for this Mac. Each row shows the
   exact download size, the longest context that fits and the `ollama pull` command. **You decide what
   to download**; ctx_tool never downloads models itself.

**Page 2 · Set the context length**

3. **Choose a model**: only the models that fit the Mac chosen on page 1.
4. **Memory by context length**: for 4K, 8K, 16K, 32K, 64K and 128K tokens, the total memory
   (model + KV cache + runtime) with the f16, q8_0 and q4_0 KV cache, and whether it fits on this Mac.
   Then enter how many tokens one request needs (or pick a task preset) and get a recommended
   `num_ctx` plus the exact commands to set it in Ollama. For MLX models there is nothing to set:
   you don't need to worry about num_ctx (see Limitations).

## How much memory the GPU can use: about 74%

A Mac's memory is not all usable by the GPU: macOS lets the GPU use only part of it (Metal's
`recommendedMaxWorkingSetSize`, the same limit Ollama uses to decide whether a model fits on the GPU).
**We measured one Mac only:** an M4 with 16 GB, where the limit was 12,713,115,648 bytes = **11.84 GiB,
74%** (2026-12-10). With num_ctx 14,336, the largest ctx_tool predicts for deepseek-r1:14b on that Mac,
the model ran 100% on the GPU. **Other Macs are untested**: for them the website assumes the same 74%
and says so. The real value may be a little higher or lower, especially for 8 GB Macs and very large
ones.

## Ranking: llmfit

[llmfit](https://github.com/AlexsJones/llmfit) gives each model a score (quality, estimated speed, fit
and context length) and uses HuggingFace names, the same as our list. ctx_tool uses only the order.
Whether a model fits is always decided by ctx_tool's own formula, and models outside our list are never
shown.

**llmfit is optimistic about a Mac's memory.** It counts all of the memory as usable by the GPU: on a
16 GB M4 it judges fit against 16 GB, although the GPU can use 11.84 GiB (llmfit's own report of the
same Mac reads `gpu_available_gb` 11.84). Its fit score gives full marks up to 70% of that memory, so
models close to the real limit look comfortable to it (a 10 GB model is 62% of 16 GB, but 84% of
11.84 GiB). ctx_tool therefore runs llmfit with each Mac's **GPU-usable** memory (74%), not the whole
memory, and still never uses llmfit's own fit judgement.

The website does not run llmfit. `tools/rank_all_macs.py` runs it once for every Mac configuration and
stores the scores in `data/llmfit_rankings.json`, with the llmfit version and date (see "Updating the
data"). llmfit's own table of Apple memory bandwidths is wrong for several chips, so each run gets a
hardware profile with Apple's figures (`data/mac_hardware/`).

**Each model is scored the way Ollama runs it on a Mac.** llmfit chooses the runtime from the computer
it runs on (on macOS: MLX; on Linux: llama.cpp) and does not allow `--force-runtime` together with
`--profile` (llmfit 1.1.22: "--profile cannot be combined with --force-runtime yet"). So the ranking is
made in two parts with the same llmfit version: the llama.cpp models are scored on Linux, the 12 MLX
models (Qwen3.5, Gemma 4, Qwen3.8) on a Mac, and the two are merged. With a profile, llmfit takes the
memory bandwidth from the profile on either system.

Current ranking: llmfit 1.1.22, 2026-12-14, 58 of 58 Mac configurations. Never scored by llmfit in any
configuration: Llama 4 Scout and Llama 4 Maverick (listed after the scored models, by size). llmfit
sizes models at the best quantization that fits (often Q8_0), not at what `ollama pull` downloads
(usually Q4_K_M), and it ranks small models high; its score is only used for the order.

## The Mac data: `data/mac_hardware/`

Every Apple silicon chip sold in a Mac (M1 to M6, including Pro, Max and Ultra): 23 chip entries, 58
configurations (chip + memory size). Memory sizes and bandwidths come from Apple's Tech Specs pages and
Newsroom, with the page and its wording for every figure; the only exception is M1's bandwidth, which
Apple never published (AnandTech's figure, marked). Details in
[`data/mac_hardware/README.md`](data/mac_hardware/README.md).

## Open the website

- **Online:** GitHub Pages serves the `docs/` folder (repository Settings › Pages › Branch `main`,
  folder `/docs`).
- **On your computer:** `python3 -m http.server -d docs 8000`, then open `http://localhost:8000`.
  (Opening `docs/index.html` directly from disk does not work: the browser blocks loading the data files.)

## Updating the data

The website code does not change when the data changes. Edit the files in `data/`, then:

| What changed | Run |
|---|---|
| A new Mac (`data/mac_hardware/mac_chips.json`) | `python3 data/mac_hardware/build_profiles.py --check data/mac_hardware/llmfit_schema.json`, then the two lines below |
| New or changed models (`data/models.json`), or a new llmfit version | `python3 tools/rank_all_macs.py` once on Linux and once on a Mac (same llmfit version), then `python3 tools/rank_all_macs.py --merge`, then the line below |
| Always, last | `python3 tools/build_site.py` (copies `data/` into `docs/data/`) |

After a change to the formulas, run `python3 tools/check_calc.py`: it checks that the website's
calculations (`docs/calc.js`) give exactly the same results as the Python formulas (`ctx_planner.py`)
for every Mac configuration and model. Commit and push; GitHub Pages updates the website.

## The model list: `data/models.json`

A curated list of 128 models. It uses llmfit's format and llmfit's model names (HuggingFace names),
but we build it ourselves:

- **Only major publishers**, only official chat / instruct releases. No small one-person
  fine-tunes, no base models, no research-only models.
- **Only models Ollama can download.** Each entry has its Ollama name. llmfit's own Ollama mapping
  is incomplete and partly wrong, so 25 names were added by hand, 2 were corrected and 8 that do
  not exist in Ollama were removed (listed under `removed`).
- **Exact download sizes, not estimates.** Read from the Ollama registry (manifest only), so they
  match `ollama list`.
- **The build a Mac actually gets.** 12 names (Gemma 4, Qwen3.5, Qwen3.8) have both a GGUF and an
  MLX build; Ollama downloads the MLX build on Apple Silicon (e.g. `qwen3.5:9b` is 7.6 GB, not
  6.6 GB). Both builds are stored under `ctx.variants`; the page uses the MLX one.
- **KV layout** for each model, read from the GGUF header or the MLX config in the registry.
- **Where a model comes from**, for distilled and fine-tuned models (e.g. `deepseek-r1:8b` is
  DeepSeek-R1-0528 distilled into Qwen3-8B).

Where each field comes from:

| Fields | Source | Checked? |
|---|---|---|
| `download_gb`, `context_length`, and in `ctx`: `runner`, `weights_gib`, `projector_gib`, `native_context`, `kv_layout`, `variants` | Read by a script from the Ollama registry (the files a Mac downloads) | Read directly, not typed by hand |
| `ctx.measured`, `ctx.mlx_measured` | Our own measurements (one M4, 16 GB) | Raw data in `experiments/` |
| `ollama_name` for 27 models, `ctx.based_on`, `ctx.notes` | Written by hand from ollama.com | Not yet reviewed by a second person |
| `hf_name`, `provider`, `parameter_count` | HuggingFace, for the release Ollama actually serves (which release: from the Ollama file) | Checked on 2026-12-10 with `experiments/models_json_build/verify_models.py` (see below). 3 models have no count on HuggingFace and use Ollama's (`parameter_count_source`) |
| `name`, `family`, `gguf_sources` | llmfit 1.1.22 | Not facts we rely on: `name` only matches llmfit's ranking, `family` only helps search, `gguf_sources` is not used at the moment |

The page shows `hf_name`. Removed on 2026-12-10 because they could not be checked or were wrong:
release date, license, MoE flag, `params_b` (e.g. llmfit gave Llama 3.1 a 2026 release date) and
`use_case` (llmfit's own description; the page now shows llmfit's live text, marked "llmfit:").
**What `verify_models.py` checks, and what it cannot.** It checks two things: that each `hf_name`
exists on HuggingFace (and has not moved), and that HuggingFace's and Ollama's parameter counts differ
by less than 10%. All 128 models pass both. It cannot tell apart releases of the same size (Phi-3 4k
vs 128k, Llama 3 vs 3.1), and a 10% margin even lets command-r v01 (35B) pass against 08-2024
(32.3B). The parameter check is skipped for the 8 models with a vision part (Ollama counts only the
text part) and is not possible for the 3 models without a HuggingFace count. The 3 corrected releases
(command-r is the 08-2024 release; phi3 and phi3:14b are the 128k releases) were **set by hand** from
the Ollama files (parameter count, 131,072-token context), not found by this check. The first run of
the check did find 6 wrong parameter counts (e.g. llama3.2:1b is 1.24B, not 1.5B).
`context_length` is read from the model file; llmfit's value was wrong for 26 models.

`ctx.checked` is meant to be set to true once an entry has been reviewed by hand; **so far no entry
has been**. `ctx.ruler_effective` is empty for every model.

Known issue: where llmfit's `name` belongs to an older release than the one Ollama serves
(command-r, phi3, phi3:14b), llmfit's score on page 1 is for that older release.

## How it works

- **Who decides what.** llmfit only ranks the models (its score). Whether a model fits is decided by
  ctx_tool's own formula, against the GPU-usable memory (about 74% of the Mac's memory).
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
  that Ollama must be restarted with `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=...`.
- **Default settings were tested on one model only** (Gemma 4 12B, 16 GB Mac, 2026-12-03): with nothing
  set, the Ollama llama.cpp build used num_ctx 4,096 and refused ~6,900- and ~20,700-token inputs with
  an error; with num_ctx 32,768 it answered all questions correctly; the MLX build answered all of them
  with nothing set. The default may differ with other Ollama versions or Macs. Data:
  `experiments/week4_runner_defaults_gemma4-12b/`.
- **With MLX models you don't need to worry about num_ctx.** Ollama's MLX engine does not use it
  (measured: a ~4,000-token input sent with num_ctx 2048 was read whole by all three models), and memory
  grows only with the text actually in the conversation. So ctx_tool recommends no num_ctx for them.
- For models with a sliding window whose files do not say which layers use it (Gemma 2/3, gpt-oss,
  Phi, Command A), every layer is counted as full attention, which overestimates memory. Page 1 marks
  these with "≥".
- ctx_tool checks memory, **not answer quality**. A model can fit 128K tokens in memory and still
  answer poorly at that length (see the RULER warning at the top).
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

## Files

| File | What it does |
|---|---|
| `docs/index.html`, `docs/app.js` | The website (two pages) |
| `docs/calc.js` | The website's calculations: which models fit, memory by context length, num_ctx |
| `docs/data/` | Copies of the data for the website (made by `tools/build_site.py`; do not edit) |
| `data/models.json` | Our curated model list |
| `data/mac_hardware/` | Every Apple silicon Mac configuration, with sources, and its llmfit profile |
| `data/llmfit_rankings.json` | llmfit's scores for every Mac configuration (made by `tools/rank_all_macs.py --merge` from `llmfit_rankings_llamacpp.json` and `llmfit_rankings_mlx.json`) |
| `tools/rank_all_macs.py` | Runs llmfit once per Mac configuration |
| `tools/build_site.py` | Copies `data/` into `docs/data/` |
| `tools/check_calc.py` | Checks that `docs/calc.js` matches the Python formulas exactly |
| `ctx_planner.py` | Memory and KV cache formulas (Python reference) |
| `catalog.py`, `ollama_registry.py` | Read `data/models.json` / the Ollama registry (used to build the model list) |
| `experiments/` | Raw data and scripts of our measurements |

The earlier local version (a Python server that read the Mac's hardware and downloaded models, and a
command-line tool) was removed on 2026-12-14; it is in the git history up to commit 504e172.

## Credits

- [llmfit](https://github.com/AlexsJones/llmfit) (MIT) for the model ranking and the model names.
- [contextwindowvramcalculator.com](https://contextwindowvramcalculator.com/methodology) for the
  per-layer KV cache method.
- [RULER](https://github.com/NVIDIA/RULER) for the effective context length results.
