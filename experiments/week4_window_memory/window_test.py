import csv, json, time, urllib.request
from datetime import datetime

MODELS = [
    "hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
]
WINDOWS = [2048, 4096, 8192, 16384, 32768]
REPEATS = 2                        # runs per window size
URL = "http://localhost:11434"
PROMPT = "Write a 200-word introduction to the ocean."

def post(path, body):
    req = urllib.request.Request(URL + path, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))

def get(path):
    return json.load(urllib.request.urlopen(URL + path, timeout=30))

fields = ["model", "window", "run", "memory_gb", "gpu_memory_gb",
          "speed_tok_s", "load_sec", "error"]
filename = f"window_test_{datetime.now():%Y%m%d_%H%M%S}.csv"

with open(filename, "x", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()

    for model in MODELS:
        for ctx in WINDOWS:
            for run in range(1, REPEATS + 1):
                row = {"model": model, "window": ctx, "run": run}
                try:
                    r = post("/api/generate", {
                        "model": model,
                        "prompt": PROMPT,
                        "stream": False,
                        "keep_alive": "2m",
                        "options": {"num_ctx": ctx, "num_predict": 200,
                                    "temperature": 0},
                    })
                    ps = get("/api/ps")
                    m = ps["models"][0] if ps["models"] else {}
                    row["memory_gb"] = round(m.get("size", 0) / 1e9, 2)
                    row["gpu_memory_gb"] = round(m.get("size_vram", 0) / 1e9, 2)
                    row["speed_tok_s"] = round(
                        r["eval_count"] / (r["eval_duration"] / 1e9), 1)
                    row["load_sec"] = round(r.get("load_duration", 0) / 1e9, 2)
                    row["error"] = ""
                except Exception as e:
                    row.update(memory_gb="", gpu_memory_gb="", speed_tok_s="",
                               load_sec="", error=str(e)[:100])
                w.writerow(row)
                f.flush()
                print(row)
                # Unload so the next run reloads with the new window size
                try:
                    post("/api/generate", {"model": model, "keep_alive": 0})
                except Exception:
                    pass
                time.sleep(2)

print(f"\nDone. Results saved to: {filename}")