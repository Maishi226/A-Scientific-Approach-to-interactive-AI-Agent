#!/usr/bin/env python3
"""Experiment: how much memory does an MLX model in Ollama use per token of input?

For every MLX model downloaded on this Mac (or the ones given with --models) it:
  1. sends requests of several input lengths, each length REPS times, in random order;
     the model is unloaded before every request, so each one starts from an empty cache;
  2. after each request records the memory (Ollama's /api/ps size, and the macOS footprint of
     the Ollama processes), plus swap and free memory, to spot runs disturbed by memory pressure;
  3. fits memory = intercept + slope x input tokens, with a 95% confidence interval for the slope;
  4. compares the slope with ctx_tool's formula (f16 KV cache, read from the model's config.json);
  5. checks once whether Ollama's MLX engine cuts the input at num_ctx (a ~4,000-token input
     sent with num_ctx 2048).
Read-only: it only talks to your local Ollama and reads ctx_tool's code; nothing is downloaded or changed.

Usage:
    python3 mlx_mem_experiment.py                      # every MLX model on this Mac
    python3 mlx_mem_experiment.py --models gemma4:12b  # just one
    python3 mlx_mem_experiment.py --reps 3             # more repeats (slower, tighter interval)
Results: mlx_mem_raw.csv (every request) and mlx_mem_summary.csv (one line per model), next to this script.
"""
import argparse
import csv
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
CTX = os.path.expanduser("~/Desktop/ctx_tool")
sys.path.insert(0, CTX)
import ctx_planner      # noqa: E402
import ollama_local     # noqa: E402
import probe_manifests  # noqa: E402

OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA
GIB = 1024 ** 3
WORDS = ("apple river stone cloud paper garden window silver market lantern forest bridge copper "
         "harbor meadow pencil rocket valley thunder candle orange planet violin desert island marble "
         "tunnel feather saddle pocket ladder anchor basket hammer jacket kettle mirror needle oyster").split()
# two-sided 95% t values by degrees of freedom
T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23, 11: 2.20,
       12: 2.18, 13: 2.16, 14: 2.14, 15: 2.13, 16: 2.12, 17: 2.11, 18: 2.10, 19: 2.09, 20: 2.09, 25: 2.06, 30: 2.04}


def t95(df):
    if df in T95:
        return T95[df]
    return 2.04 if df > 30 else T95[max(k for k in T95 if k <= df)]


def post(path, body, timeout=3600):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(path):
    with urllib.request.urlopen(OLLAMA + path, timeout=30) as r:
        return json.loads(r.read())


def unload(model):
    try:
        post("/api/generate", {"model": model, "keep_alive": 0})
    except Exception:
        pass
    time.sleep(3)


def ollama_size(model):
    for m in get("/api/ps").get("models", []):
        if m.get("name") == model or m.get("model") == model:
            return m.get("size")
    return None


def footprint_bytes():
    pids = subprocess.run(["pgrep", "-f", "ollama"], capture_output=True, text=True).stdout.split()
    total, seen = 0.0, 0
    for pid in pids:
        out = subprocess.run(["footprint", "-p", pid], capture_output=True, text=True).stdout
        m = re.search(r"Footprint:\s*([\d.]+)\s*([KMGT]?B)", out)
        if m:
            total += float(m.group(1)) * {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3, "TB": 1024 ** 4}[m.group(2)]
            seen += 1
    return total if seen else None


def swap_used_mb():
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used\s*=\s*([\d.]+)M", out)
    return float(m.group(1)) if m else None


def free_percent():
    out = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    m = re.search(r"free percentage:\s*(\d+)%", out)
    return int(m.group(1)) if m else None


def prompt(n_words, rng):
    nonce = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(24))
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return f"[{nonce}] Read the text below, then reply with the single word OK.\n\n{body}\n\nReply with OK."


def fit(points):
    """OLS of y on x: (slope, intercept, half-width of the 95% CI of the slope)."""
    n = len(points)
    if n < 3:
        return None, None, None
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    if not sxx:
        return None, None, None
    b = sum((x - mx) * (y - my) for x, y in points) / sxx
    a = my - b * mx
    sse = sum((y - a - b * x) ** 2 for x, y in points)
    se = (sse / (n - 2) / sxx) ** 0.5
    return b, a, t95(n - 2) * se


def mlx_models():
    found = []
    for name, _ in probe_manifests.list_manifests():
        try:
            info, _ = ollama_local.get_model_info(name)
        except Exception:
            continue
        if info.runner == "mlx":
            found.append(name)
    return sorted(set(found))


def formula_kib_per_token(model):
    """ctx_tool's f16 KV formula: bytes per extra token once the input is longer than any sliding window."""
    info, _ = ollama_local.get_model_info(model)
    layout = ctx_planner.layout_from_config(info.config)
    return 2.0 * layout.full / 1024, layout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="", help="comma-separated; default: every MLX model on this Mac")
    ap.add_argument("--lengths", default="1024,2048,4096,8192,16384", help="target input tokens")
    ap.add_argument("--reps", type=int, default=2, help="requests per length")
    ap.add_argument("--num-ctx", type=int, default=20480)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    lengths = [int(x) for x in args.lengths.split(",")]
    models = [m.strip() for m in args.models.split(",") if m.strip()] or mlx_models()
    if not models:
        sys.exit("No MLX model found on this Mac.")
    print(f"Ollama at {OLLAMA}. MLX models: {', '.join(models)}")
    print(f"Lengths {lengths}, {args.reps} repeats each, random order, model unloaded before every request.")
    print("Tip: close other apps first; runs with swap growing are flagged.\n")

    raw_path = os.path.join(HERE, "mlx_mem_raw.csv")
    sum_path = os.path.join(HERE, "mlx_mem_summary.csv")
    raw_new = not os.path.exists(raw_path)
    summaries = []
    with open(raw_path, "a", newline="") as raw_fh:
        raw = csv.writer(raw_fh)
        if raw_new:
            raw.writerow(["time", "model", "target_tokens", "rep", "prompt_tokens", "seconds", "ollama_size_gib",
                          "footprint_gib", "swap_used_mb_before", "swap_used_mb_after", "free_pct_after"])
        for model in models:
            try:
                formula_kib, layout = formula_kib_per_token(model)
            except Exception as error:
                print(f"{model}: cannot read its config ({error}); skipped")
                continue
            print(f"== {model}  (formula: {formula_kib:.1f} KiB/token beyond any sliding window; "
                  f"{layout.n_full} full + {layout.n_swa} window + {layout.n_fixed} fixed layers)")
            unload(model)
            r = post("/api/generate", {"model": model, "prompt": prompt(1000, rng), "stream": False,
                                       "options": {"num_ctx": args.num_ctx, "num_predict": 1}, "keep_alive": "10m"})
            tpw = r["prompt_eval_count"] / 1000
            jobs = [(t, k) for t in lengths for k in range(1, args.reps + 1)]
            rng.shuffle(jobs)
            pts_ps, pts_fp, swapped = [], [], 0
            for i, (target, rep) in enumerate(jobs, 1):
                unload(model)
                swap0 = swap_used_mb()
                t0 = time.time()
                r = post("/api/generate", {"model": model, "prompt": prompt(max(10, int(target / tpw)), rng),
                                           "stream": False, "keep_alive": "10m",
                                           "options": {"num_ctx": args.num_ctx, "num_predict": 1}})
                secs = time.time() - t0
                time.sleep(2)
                size, fp = ollama_size(model), footprint_bytes()
                swap1, free = swap_used_mb(), free_percent()
                tokens = r.get("prompt_eval_count")
                grew = swap0 is not None and swap1 is not None and swap1 - swap0 > 50
                swapped += grew
                raw.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), model, target, rep, tokens, round(secs, 1),
                              round(size / GIB, 4) if size else "", round(fp / GIB, 4) if fp else "",
                              swap0, swap1, free])
                raw_fh.flush()
                if tokens and size:
                    pts_ps.append((tokens, size))
                if tokens and fp:
                    pts_fp.append((tokens, fp))
                print(f"  [{i}/{len(jobs)}] {tokens:>6} tokens {secs:6.1f}s  ollama ps "
                      f"{size / GIB if size else float('nan'):.3f} GiB  footprint {fp / GIB if fp else float('nan'):.3f} GiB"
                      f"  free {free}%{'  SWAP GREW' if grew else ''}")

            # does the MLX engine cut the input at num_ctx?
            unload(model)
            r = post("/api/generate", {"model": model, "prompt": prompt(int(4000 / tpw), rng), "stream": False,
                                       "keep_alive": "10m", "options": {"num_ctx": 2048, "num_predict": 1}})
            cut = r.get("prompt_eval_count")
            unload(model)
            print(f"  num_ctx check: ~4,000-token input with num_ctx 2048 -> Ollama read {cut} tokens "
                  f"({'cut at num_ctx' if cut and cut <= 2100 else 'NOT cut: num_ctx ignored'})")

            # slope from inputs longer than any sliding window
            w = layout.window or 0
            row = {"model": model, "formula_kib_per_token": round(formula_kib, 2), "runs": len(jobs),
                   "runs_with_swap_growth": swapped, "num_ctx_2048_read_tokens": cut}
            for key, pts in (("ollama_ps", pts_ps), ("footprint", pts_fp)):
                b, a, hw = fit([p for p in pts if p[0] > w])
                row[f"{key}_kib_per_token"] = round(b / 1024, 2) if b is not None else ""
                row[f"{key}_ci95_kib"] = round(hw / 1024, 2) if hw is not None else ""
                row[f"{key}_ratio_to_formula"] = round(b / 1024 / formula_kib, 2) if b is not None and formula_kib else ""
                row[f"{key}_intercept_gib"] = round(a / GIB, 3) if a is not None else ""
                if b is not None:
                    print(f"  {key}: {b / 1024:.1f} ± {hw / 1024:.1f} KiB/token (95% CI)  = "
                          f"{b / 1024 / formula_kib:.2f}x the formula  (intercept {a / GIB:.2f} GiB)")
            summaries.append(row)
            print()

    if summaries:
        new = not os.path.exists(sum_path)
        with open(sum_path, "a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(summaries[0]))
            if new:
                w.writeheader()
            w.writerows(summaries)
    print("Saved", raw_path, "and", sum_path)


if __name__ == "__main__":
    main()
