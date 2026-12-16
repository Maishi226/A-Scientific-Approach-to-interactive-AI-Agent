English | [中文](README.zh-CN.md)

# Experiments

Raw data and scripts behind the "measured" statements in Local Model Config Helper. Every experiment ran on **one Mac:
an Apple M4 with 16 GB of unified memory**, with Ollama on Apple Silicon. Dates come from the files.

Not recorded at the time, and still to be added: the exact macOS version and Ollama version of each run.

Copies, not originals: the original folders on the author's Mac are unchanged. File paths that
contained the author's home folder were replaced with `~`.

Most experiments ran each setting **once or twice**. Read them as first measurements on one machine,
not as general results.

## Overview

| Folder | Date | Question | Models | Used in Local Model Config Helper for |
|---|---|---|---|---|
| `calibration/` | 2026-11-29 | Does the KV formula match the memory Ollama really uses as num_ctx (llama.cpp) or the input (MLX) grows? | llama3.2:3b, deepseek-r1:14b (llama.cpp); qwen3.5:4b, qwen3.5:9b, gemma4:12b (MLX) | The formula check in the README's Limitations |
| `mlx_memory/` | 2026-12-09 | How much memory does an MLX model use per input token? Does MLX respect num_ctx? | gemma4:12b, qwen3.5:4b, qwen3.5:9b (MLX) | `ctx.mlx_measured` in `data/models.json`; "MLX ignores num_ctx" |
| `mlx_kv_cache_type/` | 2026-12-09 | Does `OLLAMA_KV_CACHE_TYPE` (q8_0 / q4_0) change the memory of an MLX model? | qwen3.5:9b (MLX) | "KV cache setting has no effect on MLX" |
| `models_json_build/` | 2026-12-09 | Which llmfit models exist in Ollama, and what are their exact sizes and KV layouts? | 128 models | Building `data/models.json` |
| `week3_context_window/` | 2026-11-25/26 | Does a larger num_ctx change the wait, speed and memory for the same input? Is a fact in the middle of the input still found? | gemma4:12b, qwen3.5:4b, qwen3.5:9b, llama3.2:3b, deepseek-r1:14b, hf.co Gemma 4 12B GGUF | The deepseek-r1:14b slowdown example on page 2 |
| `week3_gpu_threads/` | 2026-11-25/26 | How do GPU layers (num_gpu) and CPU threads (num_thread) change speed? | llama3.2:1b/3b, qwen3.5:4b/9b, gemma4:12b, deepseek-r1:14b, hf.co Gemma 4 12B GGUF | Background only |
| `week4_window_memory/` | 2026-11-28 | How does memory change with the window size, and with the input length at a fixed 16K window? | the same models plus hf.co Qwen3.5 9B GGUF | Background for llama.cpp vs MLX memory behaviour |
| `week4_runner_defaults_gemma4-12b/` | 2026-12-03/04 | Same model (Gemma 4 12B) in three runners with default settings: Ollama MLX, Ollama GGUF, llama-server | Gemma 4 12B | Background: default num_ctx differs by runner |
| `week4_ruler/` | 2026-12-02 | RULER on Gemma 4 12B (Unsloth Q4_K_M), 2K to 16K | Gemma 4 12B | Background only |

## Main finding: llama.cpp and MLX handle num_ctx differently

Ollama runs a model either with llama.cpp (GGUF builds) or with MLX (MLX builds on Apple silicon). The two
behave differently, which is why the website tells you to set num_ctx for llama.cpp models and says you
don't need to worry about it for MLX models. All measured on one M4 with 16 GB; most settings 1 or 2 runs.

| What we measured | llama.cpp (GGUF) | MLX | Data |
|---|---|---|---|
| Memory as num_ctx grows, same short prompt (size Ollama reports) | grows with num_ctx: llama3.2:3b 2.32 → 6.05 GB, deepseek-r1:14b 8.44 → 15.82 GB (num_ctx 2K → 32K) | does not change: gemma4:12b 7.65, qwen3.5:9b 7.73, qwen3.5:4b 4.07 GB at every num_ctx from 2K to 32K | `week4_window_memory/window_test_20261128_140119.csv` |
| Memory as the input grows | reserved up front for the whole num_ctx | grows with the tokens in the conversation (qwen3.5:9b 7.18 → 7.78 GiB from ~1K to ~15.5K tokens) | `mlx_kv_cache_type/kv_f16.csv`, `mlx_memory/` |
| Input longer than num_ctx | Gemma 4 12B with nothing set (num_ctx 4,096): ~6,900- and ~20,700-token inputs refused with HTTP 400, 0 of 16 answered; with num_ctx 32,768: 8 of 8 correct | Gemma 4 12B with nothing set: the same ~6,900- and ~20,700-token inputs read whole, 16 of 16 correct; with num_ctx 2048, gemma4:12b, qwen3.5:4b and qwen3.5:9b still read a ~4,000-token input whole (3,844 / 3,861 / 3,898 tokens) | `week4_runner_defaults_gemma4-12b/`, `mlx_memory/mlx_mem_summary.csv` |
| KV cache type (`OLLAMA_KV_CACHE_TYPE` q8_0 / q4_0) | stores the KV cache in less memory (not measured here) | no effect: qwen3.5:9b 7.335 / 7.467 / 7.778 GiB at ~4K / ~8K / ~16K tokens with f16, q8_0 and q4_0 alike | `mlx_kv_cache_type/` |

So for a llama.cpp model, num_ctx decides both how much memory is taken when the model loads and how long
an input may be; it should be just big enough for the task. For an MLX model, num_ctx has no effect: only
the length of the conversation decides the memory.

## Details and known limits

### `calibration/`
- `ctx_calibration.csv`: one row per setting, predicted memory vs the size Ollama reports (`ollama ps`).
  That size is Ollama's own figure, not the true memory used (deepseek-r1:14b at 2K: 7.86 GiB, less
  than its 8.37 GiB model file).
  `ctx_calibration_summary.csv`: per-model slope (KiB per token) vs the formula.
- llama.cpp rows: num_ctx 2K, 4K, 8K, 16K, 32K with a short prompt. MLX rows: num_ctx fixed at 36,864
  and the input varied from ~800 to ~32,750 tokens.
- One run per setting.
- The two `hf.co/unsloth/...` GGUF models gave readings that cannot be right (e.g. 0.65 GB for a 12B
  model), probably a measuring problem; they are not used anywhere.
- deepseek-r1:14b at 16K and 32K was partly on the CPU (94% and 73% GPU).
- Script: `calibrate_ctx.py` (published 2026-12-14; comments in Chinese). Run on a Mac with Ollama:
  `python3 calibrate_ctx.py --models llama3.2:3b` writes `ctx_calibration.csv` and `ctx_calibration_summary.csv`
  in the current folder. It loads each model, records the size Ollama reports (`/api/ps`) and the change in
  macOS used memory, and compares them with the formula.

### `mlx_memory/`
- `mlx_mem_experiment.py`: lengths in random order, model unloaded before every request, records
  `ollama ps` size, the macOS footprint of all Ollama processes, swap and free memory after each request;
  fits a line with a 95% confidence interval; checks once whether num_ctx cuts the input.
  It imports `ollama_local.py` and `probe_manifests.py`, which were removed from the main folder on
  2026-12-14 (the website no longer reads the computer); to run it again, take them from commit 504e172.
- `mlx_mem_raw.csv`: 58 requests in two rounds (round 1: all three models, 1K to 16K, 2 repeats; round 2:
  gemma4:12b and qwen3.5:4b, 8K to 24K, 2 repeats).
- Memory is measured **after** each request, not the peak while the input is read.
- Some gemma4:12b runs had swap activity (16 GB is tight for it).
- gemma4:12b: repeats at the same length sometimes differ by exactly 0.3125 GiB (e.g. 7.90 vs 8.22 GiB
  at about 9,760 tokens; also at about 19,460 and 23,350 tokens), so its memory moves in steps.

### `mlx_kv_cache_type/`
- qwen3.5:9b (MLX), 1K / 4K / 8K / 16K, once with each KV cache type; Ollama restarted with
  `OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=<type>` between files.
- One run per setting. That the server really restarted with the new setting was not checked in its log.

### `models_json_build/`
- `llmfit_candidates.txt`: candidate models from major publishers. `llmfit_ollama_names.py` asked
  `llmfit info --json` for each (output `llmfit_ollama_names.json`).
- `ollama_sizes.py` / `ollama_sizes_mlx.py`: exact sizes and KV layouts from the Ollama registry
  (manifest and file header only, nothing downloaded), for the GGUF and the MLX build.
- The scripts expect the project folder at `~/Desktop/ctx_tool`.
- Hand corrections on top of these outputs are described in `data/models.json` (`sources`, `removed`).
- `verify_models.py`: checks that each `hf_name` exists on HuggingFace and that HuggingFace's and
  Ollama's parameter counts agree within 10% (skipped for models with a vision part); read-only, writes
  `verify_report.csv`. It cannot tell apart releases of the same size; see the main README.

### `week3_context_window/`
- `Context-size.py` → `ctx_needle_results.csv`: a secret code placed in the middle of filler text,
  num_ctx 4K to 64K, input filled to 50% or 90%, one run each. `ctx_needle_results_original.csv` is
  an earlier run: in it, the first two gemma4:12b rows (num_ctx 4K) ran with a loaded context of
  65,536 (as `ollama ps` shows) instead of 4,096, and it has 2 extra gemma4:12b rows. The later file
  `ctx_needle_results.csv` has correct contexts for these rows, adds the hf.co Gemma 4 12B Q4_K_M model
  (7 rows), and has an extra first line before the header.
- `SameInput-DiffCnx.py` → `window_only_results.csv`: the same ~3,000-token input with num_ctx 4K to
  64K, one run each. The deepseek-r1:14b example on page 2 comes from here (one run per row).
- Lengths were run from short to long, so heat build-up and length are not separated.

### `week3_gpu_threads/`
- `GPU_Thread.py` → `gpu_thread_results.csv`: (A) GPU layers 0 / 25 / 50 / 100%, (B) threads 1 to 10,
  (C) threads with the CPU only.
- `thread_order_check.py` → `thread_order_check.csv`: threads 1 and 10 alternated with a 60 s pause,
  to check whether the order (heat) explained the thread results.

### `week4_window_memory/`
- `window_test.py` → `window_test_*.csv`: window 2K to 32K, a short prompt, 2 runs each.
- `prompt-memory-test.py` → `prompt_memory_16k_*.csv`: window fixed at 16K, input at 10%, 50%, 90%.

### `week4_runner_defaults_gemma4-12b/`
- `runner_defaults_test.py` → `results.csv`: short questions (A), facts at the start of a long document
  (B, C), each runner with its default settings. `defaults_*.json`: the defaults each runner reported.
  `llama.log`: the llama-server log.
- `updated-code-result/`: a later run of the Ollama GGUF build with an updated script, including the
  error Ollama returns when the input exceeds the default 4K context, and a run with num_ctx 32K.

### `week4_ruler/`
- `leaderboard.md`: RULER result table for Gemma 4 12B (Unsloth Q4_K_M) up to 16K. Run with NVIDIA's
  [RULER](https://github.com/NVIDIA/RULER) code (not included here).

## Not included
Meeting notes and recordings, weekly reports (.docx), screenshots, the model-written HTML pages from
the week 3 coding test, and the RULER source code.
