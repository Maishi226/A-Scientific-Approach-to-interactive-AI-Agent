import requests, csv, subprocess

MODEL = "hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M"      # 以后只改这一行
FILLER = "The quick brown fox jumps over the lazy dog. " * 10 
CSV_FILE = "ctx_needle_results.csv" 

SECRET_CODE = "BLUE-7421"
NEEDLE = "The secret code is " + SECRET_CODE + ". "

CTX_LIST = [4096, 8192, 16384, 32768, 65536]
FILL_RATIOS = [0.5, 0.9]

def get_ps_line():
    out = subprocess.run(["ollama", "ps"], capture_output=True, text=True).stdout
    lines = out.strip().split("\n")
    return " ".join(lines[1].split()) if len(lines) > 1 else ""

def make_prompt(prompt_tokens):
    n_chunks = max(prompt_tokens // 100, 2)
    half = n_chunks // 2
    text = FILLER * half + NEEDLE + FILLER * (n_chunks - half)
    return text + "\nWhat is the secret code mentioned in the text above? Answer with the code only."

def run(num_ctx=4096, num_gpu=None, num_thread=None, prompt_tokens=500):
    prompt = make_prompt(prompt_tokens)
    opts = {"num_ctx": num_ctx, "temperature": 0, "num_predict": 300}
    if num_gpu is not None: opts["num_gpu"] = num_gpu
    if num_thread is not None: opts["num_thread"] = num_thread
    r = requests.post(
        "http://localhost:11434/api/generate",
        json={"model": MODEL, "prompt": prompt, "stream": False, "options": opts},
        timeout=3600,
    ).json()
    if "eval_count" not in r:
        raise RuntimeError(r.get("error", str(r)))
    answer = r.get("response", "")
    return {
        "model": MODEL,
        "num_ctx": num_ctx,
        "num_gpu": num_gpu,
        "num_thread": num_thread,
        "fill_ratio": round(prompt_tokens / num_ctx, 2),
        "prompt_tokens_requested": prompt_tokens,
        "prompt_tokens_actual": r.get("prompt_eval_count"),
        "correct": 1 if SECRET_CODE in answer else 0,
        "answer_snippet": answer.strip().replace("\n", " ")[:80],
        "load_s": r.get("load_duration", 0) / 1e9,
        "ttft_s": r.get("prompt_eval_duration", 0) / 1e9,
        "tok_per_s": r["eval_count"] / (r["eval_duration"] / 1e9),
        "ps_info": get_ps_line(),
        "error": "",
    }

fieldnames = ["model", "num_ctx", "num_gpu", "num_thread", "fill_ratio",
              "prompt_tokens_requested", "prompt_tokens_actual",
              "correct", "answer_snippet",
              "load_s", "ttft_s", "tok_per_s", "ps_info", "error"]

with open(CSV_FILE, "a", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    if f.tell() == 0:
        writer.writeheader()

    for ctx in CTX_LIST:
        repeats = 1
        for ratio in FILL_RATIOS:
            tokens = int(ctx * ratio)
            for i in range(repeats):
                try:
                    row = run(num_ctx=ctx, prompt_tokens=tokens)
                except Exception as e:
                    row = {k: "" for k in fieldnames}
                    row.update({"model": MODEL, "num_ctx": ctx,
                                "fill_ratio": ratio, "error": str(e)})
                writer.writerow(row)
                f.flush()
                print(row)

        subprocess.run(["ollama", "stop", MODEL])