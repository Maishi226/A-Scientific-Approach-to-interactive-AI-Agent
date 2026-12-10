import requests, csv, subprocess

MODEL = "hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M"
FILLER = "The quick brown fox jumps over the lazy dog. " * 10
CSV_FILE = "gpu_thread_results.csv"

SECRET_CODE = "BLUE-7421"
NEEDLE = "The secret code is " + SECRET_CODE + ". "

FIXED_CTX = 8192   
PROMPT_TOKENS = 1000    

GPU_PERCENT_LIST = [0, 25, 50, 100]
THREAD_LIST = [1, 2, 4, 6, 8, 10]        # Mac：4 个性能核 + 6 个能效核

# 实验开关：True = 跑，False = 跳过
RUN_A_GPU = True                   # A：只改 GPU 层数，线程用默认
RUN_B_THREADS_DEFAULT = True      # B：只改线程数，GPU 用默认
RUN_C_THREADS_CPU_ONLY = True     # C：num_gpu=0（全靠 CPU）时改线程数

def get_ps_line():
    out = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    lines = out.strip().split("\n")
    return " ".join(lines[1].split()) if len(lines) > 1 else ""

def get_num_layers(model):
    r = requests.post("http://localhost:11434/api/show", json={"model": model}).json()
    for key, value in r.get("model_info", {}).items():
        if key.endswith(".block_count"):
            return int(value)
    return None

def gpu_layers_from_percent(percent, num_layers):
    if percent >= 100:
        return 999
    if percent <= 0:
        return 0
    if num_layers is None:
        return None
    return round(num_layers * percent / 100)

def make_prompt(prompt_tokens):
    n_chunks = max(prompt_tokens // 100, 2)
    half = n_chunks // 2
    text = FILLER * half + NEEDLE + FILLER * (n_chunks - half)
    return text + "\nIgnore the secret code. Now write a story of about 100 words about a fox."

def run(experiment, num_gpu=None, num_thread=None):
    opts = {"num_ctx": FIXED_CTX, "temperature": 0, "num_predict": 100}
    if num_gpu is not None: opts["num_gpu"] = num_gpu
    if num_thread is not None: opts["num_thread"] = num_thread
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": MODEL, "prompt": make_prompt(PROMPT_TOKENS),
              "stream": False, "options": opts},
        timeout=3600,
    ).json()
    if "eval_count" not in r:
        raise RuntimeError(r.get("error", str(r)))
    answer = r.get("response", "")
    return {
        "experiment": experiment,
        "model": MODEL,
        "num_ctx": FIXED_CTX,
        "num_gpu": num_gpu,
        "num_thread": num_thread,
        "correct": 1 if SECRET_CODE in answer else 0, 
        "load_s": r.get("load_duration", 0) / 1e9,
        "ttft_s": r.get("prompt_eval_duration", 0) / 1e9,
        "tok_per_s": r["eval_count"] / (r["eval_duration"] / 1e9),
        "ps_info": get_ps_line(),
        "error": "",
    }

fieldnames = ["experiment", "model", "num_ctx", "num_gpu", "num_thread",
              "correct", "load_s", "ttft_s", "tok_per_s", "ps_info", "error"]

def run_config(writer, f, experiment, num_gpu=None, num_thread=None):
    subprocess.run(["ollama", "stop", MODEL])
    for i in range(2):   
        try:
            row = run(experiment, num_gpu=num_gpu, num_thread=num_thread)
        except Exception as e:
            row = {k: "" for k in fieldnames}
            row.update({"experiment": experiment, "model": MODEL,
                        "num_gpu": num_gpu, "num_thread": num_thread,
                        "error": str(e)})
        writer.writerow(row)
        f.flush()
        print(row)

with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if f.tell() == 0:
        writer.writeheader()

    if RUN_A_GPU:
        num_layers = get_num_layers(MODEL)
        print("model layers:", num_layers)
        for p in GPU_PERCENT_LIST:
            g = gpu_layers_from_percent(p, num_layers)
            if g is None:
                print("找不到层数，跳过", p, "%")
                continue
            run_config(writer, f, "A_gpu_" + str(p) + "pct", num_gpu=g)

    if RUN_B_THREADS_DEFAULT:
        for t in THREAD_LIST:
            run_config(writer, f, "B_threads_default", num_thread=t)

    if RUN_C_THREADS_CPU_ONLY:
        for t in THREAD_LIST:
            run_config(writer, f, "C_threads_cpu_only", num_gpu=0, num_thread=t)

    subprocess.run(["ollama", "stop", MODEL])