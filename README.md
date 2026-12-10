# ctx_tool

**Find a local model that fits your Mac, then set the right context length for it.**

Local models are often run with a context length that is either too small (Ollama's default for
llama.cpp models is 4,096 tokens, and in our test it refused longer inputs with an error) or far too
large (wasted memory, slow answers, and part of the model pushed onto the CPU). ctx_tool reads your Mac and your models, and shows you what each context length really
costs, so you can pick one that is big enough for your task and no bigger.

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

1. **Your Mac**: chip, unified memory, and how much of it the GPU can use, read from macOS
   (Metal's `recommendedMaxWorkingSetSize`, the same number Ollama uses to decide whether a model
   fits on the GPU).
2. **Models that fit this Mac**: models from major publishers (Qwen, Llama, Gemma, DeepSeek, Mistral,
   Phi, gpt-oss, Granite and others) that fit fully on this Mac's GPU with at least 4K tokens of
   context, ranked by [llmfit](https://github.com/AlexsJones/llmfit) or
   [whichllm](https://github.com/Andyyyy64/whichllm) (your choice). Each row shows the exact download
   size and the longest context that fits. Models you have already downloaded are marked; for the
   others the page gives the `ollama pull` command. **You decide what to download**; ctx_tool never
   downloads models itself.

**Page 2 · Set the context length**

3. **Choose a downloaded model**: the models Ollama has downloaded on this Mac.
4. **Memory by context length**: for 4K, 8K, 16K, 32K, 64K and 128K tokens, the total memory
   (model + KV cache + runtime) with the f16, q8_0 and q4_0 KV cache, and whether it fits on this Mac.
   Then enter how many tokens one request needs (or pick a task preset) and get a recommended
   `num_ctx` plus the exact commands to set it in Ollama.
5. **Speed test**: real requests to your local Ollama at 4K, 8K and 16K input tokens (or lengths you
   choose), measuring the wait before the first token (TTFT), reading speed, writing speed and how
   much of the model stays on the GPU. Optionally enter the longest wait you accept and get the
   num_ctx that stays within it.

## Requirements

- A Mac with Apple Silicon (M1 or later)
- Python 3.9 or later
- [Ollama](https://ollama.com)
- Optional, for the ranking on page 1 (install one or both):
  - [llmfit](https://github.com/AlexsJones/llmfit): `brew install AlexsJones/llmfit/llmfit`
  - [whichllm](https://github.com/Andyyyy64/whichllm): `brew install andyyyy64/whichllm/whichllm`
    (or `pip install whichllm`, Python 3.11+, in the same Python environment that runs `app.py`)

  Without a ranker, page 1 still lists the models that fit, sorted by size.

## Two rankings: llmfit and whichllm

| | llmfit (default) | whichllm |
|---|---|---|
| Ranks by | A score for this Mac: quality, estimated speed, fit and context length | Real benchmark results (Artificial Analysis, LiveBench, Chatbot Arena), newer generations first |
| Shows | Every model in our list that fits | Only the models it has benchmark results for (13 of the 74 that fit a 16 GB M4 when checked on 2026-12-09, before the GPU limit was read from macOS) |
| Names | HuggingFace names, the same as our list | Often a GGUF repo (`unsloth/gemma-4-12b-it-GGUF`); matched to our list by base name |

Both only set the order. Whether a model fits is always decided by ctx_tool's own algorithm, and
models outside our list are never shown.

## Run the website

```bash
git clone https://github.com/Maishi226/A-Scientific-Approach-to-interactive-AI-Agent.git
cd A-Scientific-Approach-to-interactive-AI-Agent
pip install -r requirements-web.txt
python3 app.py
```

Your browser opens at `http://127.0.0.1:8765`. Use `--port 9000` for another port or
`--no-browser` to skip opening the browser.

Everything runs on your Mac. The page talks only to this small Python server, which reads your
hardware and Ollama's model folder, calls llmfit if it is installed, and talks to your local Ollama
for the speed test. Only the speed test needs Ollama to be running.

After changing `data/models.json` or any `.py` file, restart `app.py`; it reads them once at start.

## Command-line tools

```bash
python3 run_plan.py llama3.2:3b               # memory plan and largest context that fits
python3 run_plan.py llama3.2:3b --need 6000   # recommended num_ctx for a 6,000-token task
python3 bench_ctx.py llama3.2:3b              # speed test at 4K, 8K and 16K input tokens
python3 bench_ctx.py llama3.2:3b --levels 4096 8192 32768 --runs 3
```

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
| `name`, `family`, `gguf_sources` | llmfit 1.1.22 | Not facts we rely on: `name` only matches llmfit's ranking, `family` only helps search, `gguf_sources` only matches whichllm's names |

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

- **Who decides what.** llmfit or whichllm only ranks the models (its score). Whether a model fits is decided by
  ctx_tool's own algorithm, which is stricter than llmfit's on a Mac: llmfit counts all unified
  memory as GPU memory, while macOS lets the GPU use only part of it.
- **Model details** for downloaded models are read from the files Ollama downloaded
  (`~/.ollama/models`, or `OLLAMA_MODELS`), so `hf.co/...` models work too.
- **KV cache** is counted layer by layer, the same way as
  [contextwindowvramcalculator.com](https://contextwindowvramcalculator.com/methodology):
  full-attention layers grow with every token, sliding-window layers stop growing at their window,
  and linear / recurrent layers keep a fixed-size state.
  `KV(T) = bytes per value x (FULL x T + SWA x min(T, window))`
- **Fits** means the KV cache fits in 90% of the GPU memory left after the model (weights plus the
  vision part, if any) and a 0.5 GiB runtime allowance.
- **llama.cpp vs MLX.** llama.cpp (GGUF) reserves memory for the whole `num_ctx` when the model loads;
  MLX grows memory with the tokens actually in the conversation, whatever `num_ctx` is.
- **Speed test**: `num_ctx` is fixed for the whole test so the model loads once and only the input
  length changes; every prompt starts with a random string so the prompt cache cannot be reused.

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
  (for these three models, from `ctx.mlx_measured`), or "No data". Page 2 shows that measured table,
  and the speed test runs every chosen length and shows the memory Ollama reports. The measurements come
  from one M4 with 16 GB and are memory right after the request, not the peak while the input is read;
  the table shows the highest run at each length.
- **q8_0 / q4_0 KV cache figures are not measured.** They follow llama.cpp's storage format (1.0625
  and 0.5625 bytes per value instead of 2 for f16), so the KV cache itself should be right, but whether
  Ollama uses extra memory with these settings (it also needs Flash Attention) has not been tested.
  The website and `run_plan.py` recommend them only when the default f16 does not fit, and always say
  that Ollama must be restarted with `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=...`.
- **Default settings were tested on one model only** (Gemma 4 12B, 16 GB Mac, 2026-12-03): with nothing
  set, the Ollama llama.cpp build used num_ctx 4,096 and refused ~6,900- and ~20,700-token inputs with
  an error; with num_ctx 32,768 it answered all questions correctly; the MLX build answered all of them
  with nothing set. The default may differ with other Ollama versions or Macs. Data:
  `experiments/week4_runner_defaults_gemma4-12b/`.
- **Ollama's MLX engine ignores num_ctx** (measured: a ~4,000-token input sent with num_ctx 2048 was
  read whole by all three models). So for MLX models ctx_tool recommends no num_ctx; only the input
  length controls memory.
- For models with a sliding window whose files do not say which layers use it (Gemma 2/3, gpt-oss,
  Phi, Command A), every layer is counted as full attention, which overestimates memory. Page 1 marks
  these with "≥".
- The speed test uses random filler text: it measures speed and memory, **not answer quality**.
  A model can fit 128K tokens in memory and still answer poorly at that length (see the RULER
  warning at the top).
- For MLX models only the f16 KV cache is shown: Ollama's KV cache setting has no effect on MLX models
  (measured: with `OLLAMA_KV_CACHE_TYPE` set to q8_0 or q4_0, qwen3.5:9b used exactly the same memory as with f16).
- The vision part of multimodal models is counted as part of the model (Ollama loads it onto the GPU
  too), but the extra memory it uses while reading an image is not.
- Below the shortest tested length, the wait-time advice extends the line through the two shortest
  results (fixed part + time per token); it is a rough estimate and is labelled as one.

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
- **The GPU limit is read, not estimated**: Metal's `recommendedMaxWorkingSetSize`, read with a
  one-line Swift program (needs Apple's command line tools, `xcode-select --install`), or else the
  value in Ollama's log (`library=Metal ... total=`). If neither can be read, ctx_tool stops and says
  so instead of guessing. On a 16 GB M4 (2026-12-10) both gave 11.84 GiB, 74% of memory, and
  deepseek-r1:14b with num_ctx 14,336 (the largest ctx_tool now predicts) ran 100% on the GPU. An
  earlier version used 68%, which was about 1 GiB too low on this Mac.

## Experiments

The raw data and scripts behind every "measured" statement are in [`experiments/`](experiments/),
with a README that lists what each experiment tested, on which model, and its limits.

## Files

| File | What it does |
|---|---|
| `app.py` | FastAPI server for the website |
| `web_core.py` | The logic behind the website |
| `static/index.html` | The web page (two pages in one file) |
| `data/models.json` | Our curated model list |
| `catalog.py` | Reads `data/models.json` and matches Ollama names to llmfit names |
| `llmfit_bridge.py` | Asks llmfit for its ranking (optional) |
| `whichllm_bridge.py` | Asks whichllm for its ranking and matches its names to our list (optional) |
| `run_plan.py` | Command-line memory plan and num_ctx recommendation |
| `bench_ctx.py` | Command-line speed test |
| `ctx_planner.py` | Memory and KV cache formulas |
| `hw_fit_mac.py` | Reads the Mac's chip, memory and GPU memory limit |
| `ollama_local.py` | Reads downloaded models from Ollama's model folder |
| `ollama_registry.py` | Reads models from the Ollama registry |
| `probe_manifests.py` | Lists downloaded models |
| `experiments/` | Raw data and scripts of our measurements |

## Credits

- [llmfit](https://github.com/AlexsJones/llmfit) (MIT) for the model ranking and the model names.
- [whichllm](https://github.com/Andyyyy64/whichllm) (MIT) for the benchmark-based ranking.
- [contextwindowvramcalculator.com](https://contextwindowvramcalculator.com/methodology) for the
  per-layer KV cache method.
- [RULER](https://github.com/NVIDIA/RULER) for the effective context length results.
