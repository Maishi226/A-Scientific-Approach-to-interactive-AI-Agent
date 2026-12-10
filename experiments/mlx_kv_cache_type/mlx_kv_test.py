#!/usr/bin/env python3
"""Does OLLAMA_KV_CACHE_TYPE change the KV cache memory of an MLX model in Ollama?

Run it once per Ollama setting (f16, then q8_0, then optionally q4_0). For each input length it:
  1. unloads the model, so every length starts from an empty cache,
  2. sends one request with that much input (and asks for 1 output token),
  3. records the memory: Ollama's own figure (/api/ps) and the macOS footprint of the Ollama processes.
Memory per token = the slope of memory against input tokens, so the fixed part (the weights) cancels out.

Usage:
    python3 mlx_kv_test.py --label f16
    python3 mlx_kv_test.py --label q8_0
Results: kv_<label>.csv next to this script, and a summary line at the end.
Only talks to your local Ollama; nothing is downloaded.
"""
import argparse
import csv
import json
import os
import random
import re
import subprocess
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
OLLAMA = os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
if not OLLAMA.startswith("http"):
    OLLAMA = "http://" + OLLAMA
WORDS = ("apple river stone cloud paper garden window silver market lantern forest bridge copper "
         "harbor meadow pencil rocket valley thunder candle orange planet violin desert island marble "
         "tunnel feather saddle pocket ladder anchor basket hammer jacket kettle mirror needle oyster").split()
GB = 1024 ** 3


def post(path, body, timeout=1800):
    req = urllib.request.Request(OLLAMA + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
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


def ollama_ps(model):
    for m in get("/api/ps").get("models", []):
        if m.get("name") == model or m.get("model") == model:
            return m.get("size"), m.get("size_vram")
    return None, None


def footprint_bytes():
    """Sum of the macOS 'footprint' of every Ollama process (includes GPU memory the process owns)."""
    pids = subprocess.run(["pgrep", "-f", "ollama"], capture_output=True, text=True).stdout.split()
    total, seen = 0, 0
    for pid in pids:
        out = subprocess.run(["footprint", "-p", pid], capture_output=True, text=True).stdout
        m = re.search(r"Footprint:\s*([\d.]+)\s*([KMGT]?B)", out)
        if not m:
            continue
        mult = {"B": 1, "KB": 1024, "MB": 1024 ** 2, "GB": 1024 ** 3, "TB": 1024 ** 4}[m.group(2)]
        total += float(m.group(1)) * mult
        seen += 1
    return (total if seen else None), seen


def prompt(n_words, rng):
    nonce = "".join(rng.choice("abcdefghijklmnopqrstuvwxyz0123456789") for _ in range(24))
    body = " ".join(rng.choice(WORDS) for _ in range(n_words))
    return f"[{nonce}] Read the text below, then reply with the single word OK.\n\n{body}\n\nReply with OK."


def slope(points):
    """Least-squares slope of y against x."""
    n = len(points)
    if n < 2:
        return None
    mx = sum(x for x, _ in points) / n
    my = sum(y for _, y in points) / n
    sxx = sum((x - mx) ** 2 for x, _ in points)
    return sum((x - mx) * (y - my) for x, y in points) / sxx if sxx else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="the OLLAMA_KV_CACHE_TYPE Ollama is running with, e.g. f16 or q8_0")
    ap.add_argument("--model", default="qwen3.5:9b")
    ap.add_argument("--lengths", default="1024,4096,8192,16384", help="target input tokens")
    ap.add_argument("--num-ctx", type=int, default=20480)
    args = ap.parse_args()
    rng = random.Random()
    lengths = [int(x) for x in args.lengths.split(",")]

    print(f"Ollama at {OLLAMA}, model {args.model}, label {args.label}")
    print("Environment seen by this script: OLLAMA_KV_CACHE_TYPE =", os.environ.get("OLLAMA_KV_CACHE_TYPE", "(not set here; "
          "what matters is how 'ollama serve' was started)"))

    # words per token, measured once
    unload(args.model)
    r = post("/api/generate", {"model": args.model, "prompt": prompt(1000, rng), "stream": False,
                               "options": {"num_ctx": args.num_ctx, "num_predict": 1}, "keep_alive": "10m"})
    tokens_per_word = r["prompt_eval_count"] / 1000
    print(f"Calibration: {tokens_per_word:.2f} tokens per word")

    rows = []
    for target in lengths:
        unload(args.model)
        words = max(10, int(target / tokens_per_word))
        t0 = time.time()
        r = post("/api/generate", {"model": args.model, "prompt": prompt(words, rng), "stream": False,
                                   "options": {"num_ctx": args.num_ctx, "num_predict": 1}, "keep_alive": "10m"})
        secs = time.time() - t0
        time.sleep(2)
        size, size_vram = ollama_ps(args.model)
        fp, nproc = footprint_bytes()
        row = {"label": args.label, "model": args.model, "target_tokens": target,
               "prompt_tokens": r.get("prompt_eval_count"), "seconds": round(secs, 1),
               "ollama_size_gib": round(size / GB, 3) if size else None,
               "ollama_size_vram_gib": round(size_vram / GB, 3) if size_vram else None,
               "footprint_gib": round(fp / GB, 3) if fp else None, "ollama_processes": nproc}
        rows.append(row)
        print(f"  {row['prompt_tokens']:>6} tokens  {secs:6.1f}s   ollama ps {row['ollama_size_gib']} GiB   "
              f"footprint {row['footprint_gib']} GiB ({nproc} processes)")

    path = os.path.join(HERE, f"kv_{args.label}.csv")
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for key in ("footprint_gib", "ollama_size_gib"):
        pts = [(r["prompt_tokens"], r[key] * GB) for r in rows if r[key] is not None and r["prompt_tokens"]]
        s = slope(pts)
        print(f"Memory per token ({key.replace('_gib', '')}): " + (f"{s / 1024:.1f} KiB/token" if s is not None else "n/a"))
    print("Saved", path)
    unload(args.model)


if __name__ == "__main__":
    main()
