# ctx_tool

**Set the right context length for a local model you have already downloaded, on your Mac.**

Local models are often run with a context length that is either too small (the input gets cut off
without warning) or far too large (wasted memory, slow answers, and part of the model pushed onto
the CPU). ctx_tool reads your Mac and your downloaded model, and shows you what each context length
really costs, so you can pick one that is big enough for your task and no bigger.

> **Don't just set num_ctx to 128K.** A model's advertised context length is not what it can really
> use. In NVIDIA's [RULER benchmark](https://github.com/NVIDIA/RULER), almost every model tested
> dropped below the pass mark before its advertised length: **InternLM2.5 7B** is advertised at
> 1M tokens but really works up to **4K**, and **Llama 3.1 8B** is advertised at 128K but works up to
> **32K** ([paper](https://arxiv.org/abs/2404.06654)). A huge setting also costs memory and makes
> every answer slower. Set num_ctx just big enough for your task.

ctx_tool does **not** choose a model for you. To find models that fit your hardware, use
[llmfit](https://github.com/AlexsJones/llmfit), download one with Ollama, then come back here.

## What it shows

1. **Your Mac**: chip, unified memory, and how much of it the GPU can use
   (68% of memory up to 36 GB, 75% above, or your own `iogpu.wired_limit_mb` setting).
2. **Memory by context length**: for 4K, 8K, 16K, 32K, 64K and 128K tokens, the total memory
   (model + KV cache + runtime) with the f16, q8_0 and q4_0 KV cache, and whether it fits on this Mac.
   Lengths that do not fit, or that the model does not support, are still shown for reference.
3. **A num_ctx for your task**: enter how many tokens one request needs and get a recommended
   `num_ctx` plus the exact commands to set it in Ollama.
4. **Speed test**: real requests to your local Ollama at 4K, 8K and 16K input tokens (or lengths you
   choose), measuring the wait before the first token (TTFT), reading speed, writing speed and how
   much of the model stays on the GPU, with a plain-language summary of how speed changes as the
   input grows.

## Requirements

- A Mac with Apple Silicon (M1 or later)
- Python 3.9 or later
- [Ollama](https://ollama.com) with at least one model downloaded (`ollama pull llama3.2:3b`)

## Run the website

```bash
git clone https://github.com/Maishi226/A-Scientific-Approach-to-interactive-AI-Agent.git
cd A-Scientific-Approach-to-interactive-AI-Agent
pip install -r requirements-web.txt
python3 app.py
```

Your browser opens at `http://127.0.0.1:8765`. Use `--port 9000` for another port or
`--no-browser` to skip opening the browser.

Everything runs on your Mac. The page talks only to this small Python server and to your local
Ollama; nothing is uploaded. Steps 1 to 3 work without Ollama running; the speed test needs it.

## Command-line tools

The same features are available in the terminal:

```bash
python3 run_plan.py llama3.2:3b               # memory plan and largest context that fits
python3 run_plan.py llama3.2:3b --need 6000   # recommended num_ctx for a 6,000-token task
python3 bench_ctx.py llama3.2:3b              # speed test at 4K, 8K and 16K input tokens
python3 bench_ctx.py llama3.2:3b --levels 4096 8192 32768 --runs 3
```

## How it works

- **Model details** are read from the files Ollama downloaded (`~/.ollama/models`, or `OLLAMA_MODELS`),
  so no internet is needed and `hf.co/...` models work too. Models that are not downloaded are read
  from the Ollama registry instead.
- **KV cache** is counted layer by layer, the same way as
  [contextwindowvramcalculator.com](https://contextwindowvramcalculator.com/methodology):
  full-attention layers grow with every token, sliding-window layers stop growing at their window,
  and linear / recurrent layers keep a fixed-size state.
  `KV(T) = bytes per value x (FULL x T + SWA x min(T, window))`
- **Fits** means the KV cache fits in 90% of the GPU memory left after the model weights and a
  0.5 GB runtime allowance.
- **Speed test**: `num_ctx` is fixed for the whole test so the model loads once and only the input
  length changes; every prompt starts with a random string so the prompt cache cannot be reused.

## Limitations

- Memory figures are estimates. Real use can differ by roughly 10%, more for unusual architectures.
- The speed test uses random filler text: it measures speed and memory, **not answer quality**.
  A model can fit 128K tokens in memory and still answer poorly at that length (see the RULER
  warning at the top).
- For models with a sliding window whose files do not say which layers use it, every layer is
  counted as full attention, which overestimates memory.
- For MLX models only the f16 KV cache is shown.
- The vision part of multimodal models is not included in the memory figures.

## Files

| File | What it does |
|---|---|
| `app.py` | FastAPI server for the website |
| `web_core.py` | The logic behind the website |
| `static/index.html` | The web page |
| `run_plan.py` | Command-line memory plan and num_ctx recommendation |
| `bench_ctx.py` | Command-line speed test |
| `ctx_planner.py` | Memory and KV cache formulas |
| `hw_fit_mac.py` | Reads the Mac's chip, memory and GPU memory limit |
| `ollama_local.py` | Reads downloaded models from Ollama's model folder |
| `ollama_registry.py` | Reads models from the Ollama registry |
| `probe_manifests.py` | Lists downloaded models |
