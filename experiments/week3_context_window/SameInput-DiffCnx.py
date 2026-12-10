import requests, csv, subprocess

MODEL = "hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M"      # 以后只改这一行
CSV_FILE = "window_only_results.csv"

FILLER = "The quick brown fox jumps over the lazy dog. " * 10   # 约 100 个 token
INPUT_TOKENS = 3000       # 输入固定，比最小窗口 4096 小，保证不会被截断
CTX_LIST = [4096, 8192, 16384, 32768, 65536]
REPEATS = 1

def get_ps_line():
    out = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    lines = out.strip().split("\n")
    return " ".join(lines[1].split()) if len(lines) > 1 else ""

def make_prompt(run_id):
    # 开头加一个每次不同的编号，避免 Ollama 复用上一次的缓存而让等待时间失真
    return ("Run " + str(run_id) + ". " + FILLER * (INPUT_TOKENS // 100)
            + "\nSummarize the text above in two sentences.")

def run(num_ctx, run_id):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": MODEL, "prompt": make_prompt(run_id), "stream": False,
              "options": {"num_ctx": num_ctx, "temperature": 0, "num_predict": 100}},
        timeout=3600,
    ).json()
    if "eval_count" not in r:
        raise RuntimeError(r.get("error", str(r)))
    return {
        "model": MODEL,
        "num_ctx": num_ctx,
        "repeat": run_id,
        "prompt_tokens_actual": r.get("prompt_eval_count"),
        "load_s": r.get("load_duration", 0) / 1e9,
        "ttft_s": r.get("prompt_eval_duration", 0) / 1e9,
        "tok_per_s": r["eval_count"] / (r["eval_duration"] / 1e9),
        "ps_info": get_ps_line(),
        "error": "",
    }

fieldnames = ["model", "num_ctx", "repeat", "prompt_tokens_actual",
              "load_s", "ttft_s", "tok_per_s", "ps_info", "error"]

with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if f.tell() == 0:
        writer.writeheader()

    for ctx in CTX_LIST:
        subprocess.run(["ollama", "stop", MODEL])      # 每个窗口大小都从干净状态开始
        for i in range(1, REPEATS + 1):
            try:
                row = run(ctx, i)
            except Exception as e:
                row = {k: "" for k in fieldnames}
                row.update({"model": MODEL, "num_ctx": ctx, "repeat": i, "error": str(e)})
            writer.writerow(row)
            f.flush()
            print(row)

    subprocess.run(["ollama", "stop", MODEL])