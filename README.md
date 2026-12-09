# ctx_tool

**Find a local model that fits your Mac, then set the right context length for it.**

Local models are often run with a context length that is either too small (the input gets cut off
without warning) or far too large (wasted memory, slow answers, and part of the model pushed onto
the CPU). ctx_tool reads your Mac and your models, and shows you what each context length really
costs, so you can pick one that is big enough for your task and no bigger.

> **Don't just set num_ctx to 128K.** A model's advertised context length is not what it can really
> use. In NVIDIA's [RULER benchmark](https://github.com/NVIDIA/RULER), almost every model tested
> dropped below the pass mark before its advertised length: **InternLM2.5 7B** is advertised at
> 1M tokens but really works up to **4K**, and **Llama 3.1 8B** is advertised at 128K but works up to
> **32K** ([paper](https://arxiv.org/abs/2404.06654)). A huge setting also costs memory and makes
> every answer slower. Set num_ctx just big enough for your task.

## The two pages

**Page 1 · Find a model**

1. **Your Mac**: chip, unified memory, and how much of it the GPU can use
   (68% of memory up to 36 GB, 75% above, or your own `iogpu.wired_limit_mb` setting).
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
| Shows | Every model in our list that fits | Only the models it has benchmark results for (13 of the 74 that fit a 16 GB M4) |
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
but we build and check it ourselves:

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

Everything outside the `ctx` field is copied from llmfit; `ctx` is ours (runner, sizes, KV layout,
measurements, notes, and `checked`, set to true once an entry has been checked by hand).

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
- **Fits** means the KV cache fits in 90% of the GPU memory left after the model weights and a
  0.5 GB runtime allowance.
- **llama.cpp vs MLX.** llama.cpp (GGUF) reserves memory for the whole `num_ctx` when the model loads;
  MLX grows memory with the tokens actually in the conversation, whatever `num_ctx` is.
- **Speed test**: `num_ctx` is fixed for the whole test so the model loads once and only the input
  length changes; every prompt starts with a random string so the prompt cache cannot be reused.

## Limitations

- Memory figures are estimates. Real use can differ by roughly 10%, more for unusual architectures.
- **Memory is predicted for llama.cpp (GGUF) models only.** For MLX models (measured on gemma4:12b,
  qwen3.5:4b, qwen3.5:9b) memory followed the formula up to about 8K tokens of input, but between 8K
  and 16K it grew 1.2 to 3.6 times faster, so no memory figures are shown for MLX: page 1 lists an MLX
  build when the model itself fits and shows its context as "Not predicted", page 2 shows no memory
  table, and the speed test runs every chosen length and shows the measured memory.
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
- The vision part of multimodal models is not included in the memory figures.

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

## Credits

- [llmfit](https://github.com/AlexsJones/llmfit) (MIT) for the model ranking and the model names.
- [whichllm](https://github.com/Andyyyy64/whichllm) (MIT) for the benchmark-based ranking.
- [contextwindowvramcalculator.com](https://contextwindowvramcalculator.com/methodology) for the
  per-layer KV cache method.
- [RULER](https://github.com/NVIDIA/RULER) for the effective context length results.
