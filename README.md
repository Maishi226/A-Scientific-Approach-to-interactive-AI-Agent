English | [中文](README.zh-CN.md)

# Local Model Config Helper

Part of the course project *A Scientific Approach to interactive AI Agent*.

**Find a local model that fits your Mac or Windows PC, then set the right context length for it.**

Local models are often run with a context length that is either too small (Ollama's default for
llama.cpp models on a 16 GB Mac is 4,096 tokens, and in our test it refused longer inputs with an error) or far too
large (wasted memory, slow answers, and part of the model pushed onto the CPU). Local Model Config Helper shows you
which models fit your computer and what each context length really costs, so you can pick one that is big
enough for your task and no bigger.

**It is a website: nothing to install, and nothing is read from your computer.** You choose your computer
(a Mac: chip and memory; a Windows PC: graphics card and its memory); everything else comes from our data files.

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

## Use it

- **Online:** <https://maishi226.github.io/local-model-config-helper/> (GitHub Pages,
  served from the `docs/` folder of the `main` branch). English and Chinese: switch at the top right of the page.
- **On your computer:** `python3 -m http.server -d docs 8000`, then open `http://localhost:8000`.
  (Opening `docs/index.html` directly from disk does not work: the browser blocks loading the data files.)

## The two pages

**Page 1 · Find a model**

1. **Your computer**: choose **Mac** or **Windows** (nothing is chosen at first). Mac: the chip and the memory size.
   Windows: NVIDIA or AMD, desktop or laptop, then the card, then its memory (VRAM). Not sure? A pop-up shows how to find
   them (About This Mac, or Task Manager on Windows). The page
   shows the memory, how much of it the GPU can use (about 74%, see "Main limitations") and the memory bandwidth,
   each with its source.
2. **Models that fit your computer**: models from major publishers (Qwen, Llama, Gemma, DeepSeek, Mistral,
   Phi, gpt-oss, Granite and others) that fit fully on its GPU with at least 4K tokens of
   context, with two rankings side by side for this computer: **our score** (benchmark quality first, speed
   only counts when a model is too slow; see [`model_rank/`](model_rank/)) and the score of
   [llmfit](https://github.com/AlexsJones/llmfit). Models are ordered by our score; llmfit's score and rank
   are shown for comparison. On Windows only the 129 llama.cpp entries are listed (MLX runs on Macs only). Each row shows the
   exact download size and the longest context that fits. **You decide what to download**; the
   website never downloads models itself. Click **Select** on a row to go to page 2 with that model.

**Page 2 · Set the context length** (the chosen model is shown at the top)

3. **Set it up**, command first. For llama.cpp models: pick a task preset or enter how many tokens one
   request needs (input + output) and get a recommended context length (`num_ctx` in Ollama), plus
   **one command** to paste into Terminal (Mac) or PowerShell (Windows): it checks that Ollama is installed and
   running, downloads the model, and makes a copy of it with this num_ctx (e.g. `qwen3:8b-16k`).
   The command never changes Ollama's own settings: when the recommendation needs a q8_0 or q4_0
   KV cache, the page says so and gives the manual steps. For MLX models there is nothing to set:
   no context length is needed (long inputs still cost memory and time, which the page says), and the page
   gives the command (download only) straight away (see [METHODOLOGY.md](METHODOLOGY.md#limitations)).
4. **More details** (for those who want them): for 4K, 8K, 16K, 32K, 64K and 128K tokens, the total
   memory (model + KV cache + runtime) with the f16, q8_0 and q4_0 KV cache and whether it fits on your
   computer; for MLX models, our measurements. Technical explanations are folded and open on click.

## Mac vs Windows: the difference

**Memory size decides how large a model fits. Memory bandwidth mostly decides how fast it writes.**

| | Mac (unified memory) | Windows PC (graphics card) |
|---|---|---|
| Memory the GPU can use | **Large**: shared with the whole system, 8–512 GB in total | **Small**: only the card's own memory (VRAM), 4–32 GB |
| Bandwidth | **Usually lower**: 68–614 GB/s (Ultra chips: 800–1,200) | **Usually higher**: 128–1,792 GB/s, and half of the cards have 384 or more |
| So | Fits larger models, but usually writes more slowly | Usually writes faster, but cannot fit very large models |

The figures are the specifications of the Macs and the NVIDIA and AMD cards in our data. Which one is faster is
worked out from the bandwidth; we have not tested a Windows PC.

## Main limitations

- **About 74% of a Mac's memory is assumed usable by the GPU.** Measured on one Mac only (M4, 16 GB);
  for every other Mac it is an untested suggestion, and the page says so.
- **Windows is not tested at all.** The same 74% is used for the memory of every graphics card, and fit, speed and
  rankings are calculated. The PowerShell command has not been tried on a Windows PC. Only NVIDIA GeForce RTX 30, 40
  and 50 and AMD Radeon RX 6000, 7000 and 9000 cards are supported for now: no Intel, and no PC without such a card.
- **Many AMD cards are not on Ollama's list for Windows** (read 2026-12-17: only the desktop RX 7600, 7600 XT,
  7700 XT, 7800 XT, 7900 GRE, 7900 XT and 7900 XTX are).
  The others should work through Vulkan; the page says which cards these are.
- **Memory is predicted for llama.cpp (GGUF) models only.** For MLX models we show our own
  measurements (one M4, 16 GB) where we have them; above about 8K tokens MLX memory did not follow the
  formula.
- **The formula was checked on two llama.cpp models only**, against the size Ollama reports, one run
  each.
- **Two rankings, neither decides fit.** llmfit (1.1.22, computed in advance for every Mac and graphics card) ranks small
  models high and sizes models at a higher quantization than Ollama downloads. Our score
  ([`model_rank/`](model_rank/)) uses public benchmark results merged by whichllm; models without a
  benchmark result are not scored, and it is not yet checked against our own tests.
- **Memory, not answer quality**: a model can fit 128K tokens and still answer poorly at that length.

Details, sources and all assumptions: [METHODOLOGY.md](METHODOLOGY.md). Raw data and scripts of every
measurement: [`experiments/`](experiments/).

## Files

| File | What it does |
|---|---|
| `docs/index.html`, `docs/app.js` | The website (two pages, English and Chinese) |
| `docs/calc.js` | The website's calculations: which models fit, memory by context length, num_ctx |
| `docs/data/` | Copies of the data for the website (made by `tools/build_site.py`; do not edit) |
| `data/models.json` | Our curated model list |
| `data/mac_hardware/` | Every Apple silicon Mac configuration, with sources, and its llmfit profile |
| `data/llmfit_rankings.json` | llmfit's scores for every Mac configuration (made by `tools/rank_all_macs.py --merge` from `llmfit_rankings_llamacpp.json` and `llmfit_rankings_mlx.json`) |
| `tools/rank_all_macs.py` | Runs llmfit once per Mac configuration |
| `data/windows_hardware/` | NVIDIA RTX 30, 40, 50 and AMD RX 6000, 7000, 9000 cards (103 card and memory combinations), with sources, and their llmfit profiles |
| `data/llmfit_rankings_windows.json`, `tools/rank_all_windows.py` | llmfit's scores for every graphics card, and the script that makes them |
| `tools/build_site.py` | Copies `data/` into `docs/data/` |
| `tools/check_calc.py` | Checks that `docs/calc.js` matches the Python formulas exactly |
| `ctx_planner.py` | Memory and KV cache formulas, and the website's logic in Python (reference for `docs/calc.js`) |
| `ollama_registry.py` | Reads model sizes and KV layouts from the Ollama registry (used to build the model list) |
| `.github/workflows/check.yml` | Runs on every push: checks the Mac and graphics card profiles, that `docs/data/` is up to date, and `tools/check_calc.py` |
| `experiments/` | Raw data and scripts of our measurements |
| [`model_rank/`](model_rank/) | Our own model ranking (benchmark quality first, speed only as a floor), compared with llmfit's; its result is the "Our score" column on page 1 |
| `README.zh-CN.md` | This README in Chinese |
| `METHODOLOGY.md` | How fit, memory and ranking are computed; data sources; limitations and assumptions |
| `LICENSE`, `THIRD_PARTY_NOTICES.md` | MIT license; notices for material from llmfit and whichllm |

The earlier local version (a Python server that read the Mac's hardware and downloaded models, and a
command-line tool) was removed on 2026-12-14; it is in the git history up to commit 504e172.

## Credits

- [llmfit](https://github.com/AlexsJones/llmfit) (MIT) for one of the two rankings and the model names.
- [whichllm](https://github.com/Andyyyy64/whichllm) (MIT) for the benchmark data and quality formula behind
  our own ranking; the benchmark results themselves come from
  [Artificial Analysis](https://artificialanalysis.ai/), [LiveBench](https://livebench.ai/), the Open LLM
  Leaderboard and Chatbot Arena.
- [contextwindowvramcalculator.com](https://contextwindowvramcalculator.com/methodology) for the
  per-layer KV cache method.
- [RULER](https://github.com/NVIDIA/RULER) for the effective context length results.

## License

[MIT](LICENSE), © 2026 James M Huang. Material from llmfit and whichllm (both MIT): see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
