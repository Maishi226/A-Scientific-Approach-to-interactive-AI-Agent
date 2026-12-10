import requests, csv, subprocess, time

MODEL = "qwen3.5:9b"
CSV_FILE = "thread_order_check.csv"

FILLER = "The quick brown fox jumps over the lazy dog. " * 10   # 约 100 个 token
PROMPT_TOKENS = 1000
FIXED_CTX = 8192

THREAD_ORDER = [1, 10, 1, 10]     # 交替顺序：这样"发热、时间变长"就不会和线程数绑在一起
COOLDOWN_S = 60                   # 每个配置之前先让机器歇一会儿（秒）

def get_ps_line():
    out = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    lines = out.strip().split("\n")
    return " ".join(lines[1].split()) if len(lines) > 1 else ""

def make_prompt():
    return (FILLER * (PROMPT_TOKENS // 100)
            + "\nNow write a story of about 100 words about a fox.")

def run(num_thread):
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": MODEL, "prompt": make_prompt(), "stream": False,
              "options": {"num_ctx": FIXED_CTX, "temperature": 0,
                          "num_predict": 100, "num_thread": num_thread}},
        timeout=3600,
    ).json()
    if "eval_count" not in r:
        raise RuntimeError(r.get("error", str(r)))
    return {
        "model": MODEL,
        "num_thread": num_thread,
        "eval_count": r["eval_count"],     # 生成了多少 token，确认每次长度差不多
        "load_s": r.get("load_duration", 0) / 1e9,
        "ttft_s": r.get("prompt_eval_duration", 0) / 1e9,
        "tok_per_s": r["eval_count"] / (r["eval_duration"] / 1e9),
        "ps_info": get_ps_line(),
        "error": "",
    }

fieldnames = ["order", "repeat_in_config", "model", "num_thread", "eval_count",
              "load_s", "ttft_s", "tok_per_s", "ps_info", "error"]

with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if f.tell() == 0:
        writer.writeheader()

    for order, t in enumerate(THREAD_ORDER, start=1):
        subprocess.run(["ollama", "stop", MODEL])
        print("cooling down", COOLDOWN_S, "s ...")
        time.sleep(COOLDOWN_S)
        for rep in (1, 2):                 # 第 1 次含加载，生成速度看第 2 次
            try:
                row = run(t)
            except Exception as e:
                row = {k: "" for k in fieldnames}
                row.update({"model": MODEL, "num_thread": t, "error": str(e)})
            row["order"] = order
            row["repeat_in_config"] = rep
            writer.writerow(row)
            f.flush()
            print(row)

    subprocess.run(["ollama", "stop", MODEL])