"""Measure context-length speed for an Ollama model on this Mac.

First prints exactly what run_plan.py prints, then sends real requests to the local
Ollama server at several input lengths (default 4K, 8K, 16K) and prints a table:
TTFT, prefill speed, generation speed and the share of the model on the GPU.

This is a SPEED AND RESOURCE test, not a quality test: the input is synthetic text,
so it says nothing about how well the model understands a long input.

Usage:
    python3 bench_ctx.py llama3.2:3b
    python3 bench_ctx.py llama3.2:3b --need 6000          # same plan as run_plan.py, then the test
    python3 bench_ctx.py llama3.2:3b --levels 4096 8192 16384 32768
    python3 bench_ctx.py llama3.2:3b --runs 3             # slower, steadier numbers
    python3 bench_ctx.py deepseek-r1:14b --kv-cache q4_0  # Ollama started with OLLAMA_KV_CACHE_TYPE=q4_0

Requirements:
    Ollama running on this Mac (`ollama serve` or the Ollama app) with the model pulled, and
    run_plan.py, ctx_planner.py, hw_fit_mac.py, ollama_registry.py, ollama_local.py in this directory.
    Model details are read from the downloaded files, so no internet is needed (hf.co/... works too).
    No other files are changed.

How it measures (one variable at a time):
    - num_ctx is fixed for the whole test (largest level + room for the output), so Ollama
      loads the model once and only the input length changes between rows.
    - Every prompt starts with a random string, so the prompt cache cannot be reused.
    - One untimed warm-up loads the model; each level then runs once by default
      (--runs N runs it N times and shows the median).
    - TTFT is the wall-clock time from sending the request to the first streamed token
      (answer or thinking). Prefill and generation speeds come from Ollama's own counters.
    - GPU share is size_vram / size from Ollama's /api/ps for the loaded model.
"""

import argparse
import json
import random
import statistics
import time
import unicodedata
import urllib.error
import urllib.request
from types import SimpleNamespace

import ollama_registry
import run_plan
from ctx_planner import (GB, KV_TYPES, describe_layout, layout_from_config, layout_from_gguf, max_tokens,
                         plan_ctx, round_down, round_up)
from hw_fit_mac import detect
from ollama_registry import RegistryError
from ollama_local import get_model_info

OLLAMA = "http://localhost:11434"
GIB = 1024 ** 3
NS = 1e9

WORDS = (
    "river stone garden window morning engine paper silver market harbor "
    "village signal winter orange teacher bridge circle letter forest summer "
    "planet doctor music station island camera yellow pocket ladder theory "
    "travel number simple careful quiet bright heavy narrow gentle sudden "
    "build carry follow measure gather borrow reach notice change open "
    "under across between before after around during inside behind beyond"
).split()


# ---------------- Ollama HTTP ----------------
def api_get(path: str, timeout: int = 10) -> dict:
    with urllib.request.urlopen(OLLAMA + path, timeout=timeout) as response:
        return json.loads(response.read())


def api_stream(path: str, body: dict, timeout):
    request = urllib.request.Request(
        OLLAMA + path, data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        for line in response:
            if line.strip():
                yield json.loads(line)


def check_server(model: str) -> None:
    try:
        api_get("/api/version")
    except (urllib.error.URLError, OSError):
        raise SystemExit("Could not reach Ollama at localhost:11434. Start the Ollama app or run `ollama serve`.")
    names = {m.get("name") for m in api_get("/api/tags").get("models", [])}
    wanted = model if ":" in model else model + ":latest"
    if wanted not in names and model not in names:
        raise SystemExit(f"{model} is not installed. Run `ollama pull {model}` first.")


# ---------------- prompts ----------------
def filler(n_words: int, rng: random.Random) -> str:
    sentences, count = [], 0
    while count < n_words:
        k = rng.randint(8, 16)
        sentences.append(" ".join(rng.choice(WORDS) for _ in range(k)).capitalize() + ".")
        count += k
    return " ".join(sentences)


def make_prompt(n_words: int, rng: random.Random) -> str:
    nonce = f"{rng.getrandbits(64):016x}"          # defeats the prompt cache
    return (f"Session {nonce}.\n\n{filler(n_words, rng)}\n\n"
            "Continue the text above with a long new paragraph.")


# ---------------- one request ----------------
def generate(model: str, prompt: str, num_ctx: int, num_predict: int, timeout) -> dict:
    body = {
        "model": model, "prompt": prompt, "stream": True,
        "options": {"num_ctx": num_ctx, "num_predict": num_predict, "temperature": 0},
    }
    start = time.perf_counter()
    first = final = None
    for chunk in api_stream("/api/generate", body, timeout):
        if "error" in chunk:
            raise RuntimeError(chunk["error"])
        if first is None and (chunk.get("response") or chunk.get("thinking")):
            first = time.perf_counter()
        if chunk.get("done"):
            final = chunk
    end = time.perf_counter()
    if final is None:
        raise RuntimeError("Ollama did not return final statistics")
    p_n, p_d = final.get("prompt_eval_count", 0), final.get("prompt_eval_duration", 0)
    e_n, e_d = final.get("eval_count", 0), final.get("eval_duration", 0)
    return {
        "prompt_tokens": p_n,
        "ttft": (first or end) - start,
        "prefill": p_n / (p_d / NS) if p_d else float("nan"),
        "decode": e_n / (e_d / NS) if e_d else float("nan"),
        "output_tokens": e_n,
    }


def gpu_share(model: str):
    try:
        for m in api_get("/api/ps").get("models", []):
            if m.get("name") in (model, model + ":latest") or m.get("model") in (model, model + ":latest"):
                size, vram = m.get("size", 0), m.get("size_vram", 0)
                return (100 * vram / size if size else None), size / GIB, m.get("context_length")
    except (urllib.error.URLError, OSError, ValueError):
        pass
    return None, None, None


# ---------------- calibration: words -> tokens ----------------
def calibrate(model: str, num_ctx: int, rng: random.Random, timeout):
    """Fit tokens = a + b * words from two short requests. Also loads the model (warm-up)."""
    points = []
    for words in (200, 1200):
        r = generate(model, make_prompt(words, rng), num_ctx, 1, timeout)
        points.append((words, r["prompt_tokens"]))
    (w1, t1), (w2, t2) = points
    b = (t2 - t1) / (w2 - w1) if w2 != w1 and t2 > t1 else 1.3
    a = t1 - b * w1
    return a, b


def words_for(tokens: int, a: float, b: float) -> int:
    return max(50, int((tokens - a) / b))


# ---------------- memory limit ----------------
# Same budget and per-layer KV formula as run_plan.py (see ctx_planner.py):
# GPU memory limit from hw_fit_mac.py (68% of memory up to 36 GB, 75% above, or your
# iogpu.wired_limit_mb), minus weights and runtime overhead, 90% of the rest for the KV cache.
def memory_capacity(model: str, overhead: float, hw, need):
    """Returns (capacity per KV type, layout, weights GiB, plan shown by run_plan.py or None).

    The capacity dict is empty when it cannot be estimated (registry errors, unknown layout).
    """
    try:
        info, _ = get_model_info(model)                # this Mac first, then the registry
    except (RegistryError, ValueError, OSError):
        return {}, None, None, None
    try:
        layout = layout_from_config(info.config) if info.runner == "mlx" else layout_from_gguf(info.meta)
    except (KeyError, TypeError, ValueError, AttributeError):
        return {}, None, None, None
    if not layout.native:
        layout.native = info.native_ctx or 0
    weights_gb = info.weights_bytes / GB
    shown = None
    if info.runner == "llamacpp":                      # what run_plan.py printed above
        try:
            shown = plan_ctx(hw.gpu_limit_gb, overhead, run_plan.build_spec(info.meta, info.weights_bytes),
                             "llamacpp", need)
        except (KeyError, TypeError, ValueError):
            shown = None
    budget = (hw.gpu_limit_gb - weights_gb - overhead) * 0.9 * GB
    caps = {name: round_down(max_tokens(layout, budget, bpe)) for name, bpe in KV_TYPES}
    return caps, layout, weights_gb, shown


def explain_fit(args, hw, model_levels, skipped, caps, layout, weights_gb, shown, margin) -> None:
    """Tell the user, before the test starts, which lengths run and why any are skipped."""
    kv = args.kv_cache
    capacity = caps.get(kv)
    bpe = dict(KV_TYPES)[kv]
    print("-" * 76)
    print("HOW MUCH INPUT FITS")
    print("  While reading, the model keeps notes on every input token (the KV cache).")
    print("  Those notes must fit in the GPU memory left after the model itself.")
    if capacity is None:
        print("  The memory limit could not be estimated for this model, so all lengths are tested.")
    else:
        if hw.gpu_limit_is_custom:
            source = "your iogpu.wired_limit_mb setting"
        else:
            source = f"{68 if hw.ram_total_gb <= 36 else 75}% of {hw.ram_total_gb:.0f} GB"
        print(f"  GPU memory: {hw.gpu_limit_gb:.1f} GB ({source}). Model: {weights_gb:.1f} GB. "
              f"Runtime: {args.overhead:g} GB. 10% kept spare.")
        for line in describe_layout(layout, bpe, kv):
            print(f"  {line}")
        print(f"  This test assumes Ollama's KV cache is {kv}"
              f"{' (the default)' if kv == 'f16' else ''}: about {capacity:,} tokens fit on this Mac.")
        if shown and shown.max_ctx_by_memory and shown.kv_type != kv:
            print(f"  The plan above shows {shown.max_ctx_by_memory:,} tokens because it assumes a "
                  f"{shown.kv_type} KV cache,")
            print(f"  which stores the notes in less space. Ollama only uses {shown.kv_type} when started with")
            print(f"  OLLAMA_KV_CACHE_TYPE={shown.kv_type}, so that larger number does not apply to this test.")
    print(f"  Testing: {', '.join(fmt_k(x) for x in model_levels)}.")
    if skipped:
        for lv in skipped:
            print(f"  Skipping {fmt_k(lv)}: it needs about {fmt_k(round_up(lv + margin))} tokens "
                  f"(input + room for the output), more than the limit.")
        print("  Why skip: a longer input would push part of the model onto the CPU, so the test")
        print("  would measure that slowdown instead of normal speed.")
    if skipped and capacity is not None:
        need = round_up(max(skipped) + margin)
        names = [name for name, _ in KV_TYPES]
        smaller = names[names.index(kv) + 1:]
        fits = next((name for name in smaller if caps[name] >= need), None)
        if fits:
            print(f"  To test {', '.join(fmt_k(x) for x in skipped)} too, use a {fits} KV cache "
                  f"(about {caps[fits]:,} tokens fit; it may lower answer quality on long inputs):")
            print(f"    1. Quit Ollama, then run: OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE={fits} ollama serve")
            print(f"    2. In another terminal:   python3 bench_ctx.py {args.model} --kv-cache {fits}")
        elif smaller:
            print(f"  Even the smallest KV cache (q4_0, about {caps['q4_0']:,} tokens) cannot fit "
                  f"{fmt_k(max(skipped))} with this model on this Mac.")
    if kv != "f16":
        print(f"  Check: Ollama must have been started with OLLAMA_KV_CACHE_TYPE={kv}. If it was not,")
        print("  the 'On GPU' column will drop below 100% at the longer lengths.")
    print("-" * 76)


def pad(text: str, width: int, right: bool = False) -> str:
    """Pad a cell for a terminal (wide characters count as two columns)."""
    shown = sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)
    space = " " * max(0, width - shown)
    return space + text if right else text + space


def fmt_k(tokens: int) -> str:
    return f"{tokens / 1024:.1f}K".replace(".0K", "K")


def print_plan(args) -> None:
    """Print exactly what run_plan.py prints for the same arguments."""
    plan_args = SimpleNamespace(
        model=args.model, need=args.need, overhead=args.overhead, runner=None,
        debug=False, prompt_tokens=None, output_tokens=None,
    )
    ollama_registry.DEBUG = False
    try:
        run_plan.run(plan_args)
    except (ValueError, KeyError, TypeError, OSError, ZeroDivisionError, RegistryError) as error:
        print(f"Planning failed: {error}")

# ---------------- report ----------------
def report(args, hw, num_ctx, largest, rows, skipped, limit) -> None:
    rule = "=" * 76
    print()
    print(rule)
    print(f"CONTEXT SPEED TEST  ·  {args.model}  ·  {hw.chip}, {hw.ram_total_gb:.0f} GB")
    print(rule)
    print(f"num_ctx is fixed at {num_ctx:,} for every row "
          f"(largest input {fmt_k(largest)} + room for the output),")
    print("so the model loads once and only the input length changes.")
    print()
    if not rows:
        print("No results.")
        return

    head1 = ("Input", "Wait for first", "Reading speed", "Writing speed", "On GPU")
    head2 = ("tokens", "token (TTFT)", "(prefill)", "(generation)", "")
    widths = (9, 22, 16, 16, 8)
    line = lambda cells: "  " + "".join(pad(c, w, i > 0) for i, (c, w) in enumerate(zip(cells, widths)))
    print(line(head1))
    print(line(head2))
    print("  " + "-" * (sum(widths)))
    base_ttft = rows[0][1]
    for tokens, ttft, prefill, decode, gpu in rows:
        times = f"({ttft / base_ttft:.1f}x)" if base_ttft > 0 else ""
        print(line((fmt_k(int(tokens)), f"{ttft:.1f}s  {times:>7}", f"{prefill:,.0f} tok/s",
                    f"{decode:.1f} tok/s", f"{gpu:.0f}%" if gpu is not None else "?")))
    print("  (x = wait compared with the shortest input)")

    print()
    print("WHAT THIS MEANS")
    first, last = rows[0], rows[-1]
    if len(rows) > 1 and first[0] > 0 and first[1] > 0:
        print(f"  - Input {last[0] / first[0]:.1f}x longer ({fmt_k(int(first[0]))} -> {fmt_k(int(last[0]))}) "
              f"made the wait {last[1] / first[1]:.1f}x longer ({first[1]:.0f}s -> {last[1]:.0f}s).")
        if first[3] > 0:
            drop = 100 * (1 - last[3] / first[3])
            if drop >= 5:
                print(f"  - Writing speed fell {drop:.0f}% ({first[3]:.1f} -> {last[3]:.1f} tok/s) as the input grew.")
            else:
                print(f"  - Writing speed stayed about the same ({first[3]:.1f} -> {last[3]:.1f} tok/s).")
    print(f"  - At {fmt_k(int(last[0]))} input you wait about {last[1]:.0f}s before the first word appears.")
    partial = [(t, g) for t, _, _, _, g in rows if g is not None and g < 99.5]
    if partial:
        t, g = partial[0]
        print(f"  - WARNING: from {fmt_k(int(t))} only {g:.0f}% of the model is on the GPU; "
              "the rest runs on the CPU and is much slower.")
    elif all(g is not None for *_, g in rows):
        print("  - The model stayed fully on the GPU at every length.")
    print("  - Advice: keep the input as short as the task allows; every extra token costs waiting time.")

    print()
    print("NOTES")
    if skipped:
        print(f"  - Skipped {', '.join(fmt_k(x) for x in skipped)}: above the estimated limit of {limit:,} tokens "
              f"with the {args.kv_cache} KV cache (see HOW MUCH INPUT FITS above).")
    print("  - The input is random filler text: this measures speed and memory only, not answer quality.")
    runs = "1 run per length" if args.runs == 1 else f"median of {args.runs} runs per length"
    print(f"  - {runs}; numbers can vary between runs. Use --runs 3 for steadier numbers.")
    print(rule)


# ---------------- main ----------------
def main() -> None:
    ap = argparse.ArgumentParser(description="Context-length speed test for a local Ollama model.")
    ap.add_argument("model", help="Ollama model name, e.g. llama3.2:3b")
    ap.add_argument("--need", type=int, help="Passed to the run_plan.py output shown first")
    ap.add_argument("--overhead", type=float, default=0.5, help="Runtime overhead in GiB (default: 0.5)")
    ap.add_argument("--levels", type=int, nargs="+", default=[4096, 8192, 16384],
                    help="Input lengths in tokens (default: 4096 8192 16384)")
    ap.add_argument("--runs", type=int, default=1,
                    help="Timed runs per level; above 1 the median is shown (default: 1)")
    ap.add_argument("--output-tokens", type=int, default=128, help="Tokens generated per run (default: 128)")
    ap.add_argument("--kv-cache", choices=[name for name, _ in KV_TYPES], default="f16",
                    help="KV cache type Ollama is running with (default: f16, Ollama's default). "
                         "Only changes the memory limit used here; set the same type when starting Ollama.")
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    print_plan(args)
    print()

    check_server(args.model)
    hw = detect()
    caps, layout, weights_gb, shown = memory_capacity(args.model, args.overhead, hw, args.need)
    capacity = caps.get(args.kv_cache)
    native = layout.native if layout else None

    margin = args.output_tokens + 512                         # room for the output and the template
    levels = sorted(set(args.levels))
    limit = min(x for x in (capacity, native) if x) if (capacity or native) else None
    skipped = [lv for lv in levels if limit and round_up(lv + margin) > limit]
    levels = [lv for lv in levels if lv not in skipped]
    explain_fit(args, hw, levels, skipped, caps, layout, weights_gb, shown, margin)
    if not levels:
        raise SystemExit(f"No length fits the estimated limit of {limit:,} tokens. Try smaller --levels.")
    num_ctx = round_up(max(levels) + margin)

    rng = random.Random(args.seed)
    timeout = None                                            # no time limit: long inputs may take a while
    print(f"Speed test: {args.model} at {', '.join(fmt_k(x) for x in levels)} input tokens, "
          f"{args.runs} run(s) each.")
    print("Loading the model and calibrating...")
    a, b = calibrate(args.model, num_ctx, rng, timeout)

    rows = []
    try:
        for level in levels:
            results = []
            for i in range(args.runs):
                print(f"  {fmt_k(level)} run {i + 1}/{args.runs}...", end="\r", flush=True)
                results.append(generate(args.model, make_prompt(words_for(level, a, b), rng),
                                        num_ctx, args.output_tokens, timeout))
            gpu, size_gib, ps_ctx = gpu_share(args.model)
            med = lambda key: statistics.median(r[key] for r in results)
            rows.append((med("prompt_tokens"), med("ttft"), med("prefill"), med("decode"), gpu))
    except KeyboardInterrupt:
        print("\nInterrupted; showing the levels finished so far.")

    print(" " * 60, end="\r")
    report(args, hw, num_ctx, max(levels), rows, skipped, limit)

if __name__ == "__main__":
    main()
