#!/usr/bin/env python3
"""
同一个模型、三个 runner、不传任何参数 —— 测"默认配置"给用户带来的差异。

用法（一次只测一个 runner，测完再换下一个，避免互相占内存）：
  python3 runner_defaults_test.py --runner ollama --model gemma4:12b --label ollama-mlx
  python3 runner_defaults_test.py --runner ollama --model hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M --label ollama-gguf
  python3 runner_defaults_test.py --runner llamaserver --base http://127.0.0.1:8080 --label llama-server

结果追加到 results.csv，默认值原始信息存到 defaults_<label>.json。
只依赖 Python 标准库。
"""
import urllib.error, argparse, csv, json, os, random, re, statistics, subprocess, threading, time, urllib.request
from datetime import datetime

# ---------------- 测试内容 ----------------
SHORT = [  # A：短问答，所有窗口都装得下
    ("A1", "What is 17 multiplied by 23? Reply with the number only.", r"\b391\b"),
    ("A2", "What is the capital city of Australia? Reply with one word.", r"canberra"),
    ("A3", "How many days are in a leap year? Reply with the number only.", r"\b366\b"),
    ("A4", "What is the chemical symbol for sodium? Reply with the symbol only.", r"\bna\b"),
    ("A5", "What is the smallest prime number greater than 89? Reply with the number only.", r"\b97\b"),
]
FACTS = [  # 放在文档最开头的关键事实（填充文本里不含任何数字，避免误判）
    ("The access code for the north warehouse is 7342.", "What is the access code for the north warehouse?", r"\b7342\b"),
    ("Dr. Okafor's favourite fruit is the persimmon.", "What is Dr. Okafor's favourite fruit?", r"persimmon"),
    ("The backup server is located in the city of Tromso.", "In which city is the backup server located?", r"troms"),
    ("Project Heron is scheduled to launch on 14 March.", "On what date is Project Heron scheduled to launch?", r"14(th)? march|march 14"),
    ("The blue notebook contains exactly 58 pages.", "How many pages does the blue notebook contain?", r"\b58\b"),
]
B_QS = [0, 1, 2, 3, 4]   # B：约 10K token 文档，问全部 5 个事实
C_QS = [0, 2, 4]         # C：约 30K token 文档，问 3 个

SUBJ = ["The maintenance team", "A delivery driver", "The finance office", "An intern", "The night shift supervisor",
        "A visiting auditor", "The reception desk", "Someone from logistics", "The facilities manager", "A contractor"]
VERB = ["reviewed", "updated", "moved", "inspected", "archived", "recounted", "labelled", "cleaned", "checked", "sorted"]
OBJ = ["the shipping schedule", "several storage racks", "the printer queue", "a stack of invoices", "the loading dock lights",
       "the visitor log", "the spare parts list", "the meeting room chairs", "the coffee machine", "the safety posters"]
TAIL = ["before lunch.", "without any issues.", "as requested last week.", "and filed a short note.",
        "after the morning meeting.", "while waiting for approval.", "and reported nothing unusual.", "at the end of the day."]


def build_doc(target_tokens, seed, chars_per_token=4.0):
    rng = random.Random(seed)
    head = ("Below is an internal document. Read it carefully and answer the question at the end.\n\n"
            "Important notes: " + " ".join(f[0] for f in FACTS) + "\n\nDaily log:\n")
    parts, n = [head], len(head)
    target = int(target_tokens * chars_per_token)
    while n < target:
        s = f"{rng.choice(SUBJ)} {rng.choice(VERB)} {rng.choice(OBJ)} {rng.choice(TAIL)} "
        parts.append(s); n += len(s)
    return "".join(parts)


# ---------------- HTTP ----------------
def http(url, payload=None, timeout=900):
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:  # 把服务器返回的错误原文带出来
        raise RuntimeError(f"HTTP {e.code}: {e.read().decode(errors='replace')[:300]}")


def call(args, prompt):
    """只发 messages，不传 options / temperature / num_ctx 等任何参数。"""
    msgs = [{"role": "user", "content": prompt}]
    t0 = time.time()
    if args.runner == "ollama":
        r = http(args.base + "/api/chat", dict({"model": args.model, "messages": msgs, "stream": False},
                 **({"options": {"num_ctx": args.num_ctx}} if args.num_ctx else {})), args.timeout)
        wall = time.time() - t0
        ns = lambda k: (r.get(k) or 0) / 1e9
        pt, gt = r.get("prompt_eval_count"), r.get("eval_count")
        ps, gs = ns("prompt_eval_duration"), ns("eval_duration")
        return dict(content=r["message"].get("content", ""), prompt_tokens=pt, gen_tokens=gt,
                    load_s=ns("load_duration"), prompt_s=ps, gen_s=gs, wall_s=wall)
    else:
        r = http(args.base + "/v1/chat/completions", {"messages": msgs}, args.timeout)
        wall = time.time() - t0
        tm, us = r.get("timings", {}) or {}, r.get("usage", {}) or {}
        return dict(content=r["choices"][0]["message"].get("content", "") or "",
                    prompt_tokens=tm.get("prompt_n", us.get("prompt_tokens")),
                    gen_tokens=tm.get("predicted_n", us.get("completion_tokens")),
                    load_s=0.0, prompt_s=(tm.get("prompt_ms") or 0) / 1000, gen_s=(tm.get("predicted_ms") or 0) / 1000,
                    wall_s=wall)


# ---------------- 内存采样（macOS vm_stat，整机已用内存峰值） ----------------
def sys_used_gb():
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
        page = int(re.search(r"page size of (\d+)", out).group(1))
        get = lambda k: int(re.search(rf"{k}:\s+(\d+)", out).group(1))
        pages = get("Pages active") + get("Pages wired down") + get("Pages occupied by compressor")
        return pages * page / 1024**3
    except Exception:
        return None


class PeakSampler:
    def __enter__(self):
        self.peak, self.stop = sys_used_gb(), False
        def loop():
            while not self.stop:
                v = sys_used_gb()
                if v is not None and (self.peak is None or v > self.peak): self.peak = v
                time.sleep(0.5)
        self.t = threading.Thread(target=loop, daemon=True); self.t.start(); return self
    def __exit__(self, *a):
        self.stop = True; self.t.join()


# ---------------- 记录默认值 ----------------
def record_defaults(args):
    info = {"label": args.label, "runner": args.runner, "model": args.model, "time": datetime.now().isoformat()}
    n_ctx, runner_mem = None, None
    try:
        if args.runner == "ollama":
            ps = http(args.base + "/api/ps")
            info["api_ps"] = ps
            for m in ps.get("models", []):
                if m.get("name") == args.model or m.get("model") == args.model:
                    n_ctx = m.get("context_length")
                    runner_mem = round(m.get("size", 0) / 1024**3, 2)
            show = http(args.base + "/api/show", {"model": args.model})
            info["api_show_parameters"] = show.get("parameters")
            info["api_show_context_keys"] = {k: v for k, v in (show.get("model_info") or {}).items() if "context" in k}
        else:
            props = http(args.base + "/props")
            info["props"] = props
            dgs = props.get("default_generation_settings", {}) or {}
            n_ctx = dgs.get("n_ctx") or (dgs.get("params") or {}).get("n_ctx") or props.get("n_ctx")
    except Exception as e:
        info["error"] = repr(e)
    info["default_n_ctx"] = n_ctx
    with open(f"defaults_{args.label}.json", "w") as f:
        json.dump(info, f, indent=2, ensure_ascii=False)
    return n_ctx, runner_mem


# ---------------- 主流程 ----------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", choices=["ollama", "llamaserver"], required=True)
    ap.add_argument("--model", default="(loaded in llama-server)")
    ap.add_argument("--label", required=True)
    ap.add_argument("--base", default=None)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--b-tokens", type=int, default=10000)
    ap.add_argument("--c-tokens", type=int, default=30000)
    ap.add_argument("--only", default="A,B,C")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default="results.csv")
    ap.add_argument("--num-ctx", type=int, default=None, help="仅用于追加实验：给 Ollama 显式指定窗口")
    args = ap.parse_args()
    args.base = (args.base or ("http://127.0.0.1:11434" if args.runner == "ollama" else "http://127.0.0.1:8080")).rstrip("/")

    doc_b, doc_c = build_doc(args.b_tokens, 1), build_doc(args.c_tokens, 2)
    jobs = []
    if "A" in args.only:
        jobs += [("A", qid, q, pat, 0) for qid, q, pat in SHORT]
    if "B" in args.only:
        jobs += [("B", f"B{i+1}", f"{doc_b}\n\nQuestion: {FACTS[i][1]} Answer briefly.", FACTS[i][2], args.b_tokens) for i in B_QS]
    if "C" in args.only:
        jobs += [("C", f"C{i+1}", f"{doc_c}\n\nQuestion: {FACTS[i][1]} Answer briefly.", FACTS[i][2], args.c_tokens) for i in C_QS]

    baseline = sys_used_gb()
    print(f"[{args.label}] 开始前整机已用内存: {baseline and round(baseline, 2)} GB")
    fields = ["time", "label", "runner", "model", "default_n_ctx", "test", "qid", "rep", "correct",
              "prompt_tokens", "est_tokens", "prompt_vs_est", "gen_tokens", "load_s", "prompt_s", "prompt_tok_s",
              "gen_tok_s", "ttft_s", "wall_s", "peak_sys_mem_gb", "baseline_sys_mem_gb", "runner_mem_gb", "answer", "error"]
    new = not os.path.exists(args.out)
    f = open(args.out, "a", newline=""); w = csv.DictWriter(f, fieldnames=fields)
    if new: w.writeheader()

    n_ctx, runner_mem = None, None
    rows = []
    for test, qid, prompt, pat, est in jobs:
        for rep in range(1, args.reps + 1):
            row = dict(time=datetime.now().isoformat(timespec="seconds"), label=args.label, runner=args.runner,
                       model=args.model, test=test, qid=qid, rep=rep, est_tokens=est or "",
                       baseline_sys_mem_gb=baseline and round(baseline, 2))
            try:
                with PeakSampler() as s:
                    r = call(args, prompt)
                if n_ctx is None:  # 模型加载后再读默认值
                    n_ctx, runner_mem = record_defaults(args)
                ans = r["content"].strip()
                pt, gt = r["prompt_tokens"], r["gen_tokens"]
                row.update(correct=int(bool(re.search(pat, ans, re.I))), prompt_tokens=pt, gen_tokens=gt,
                           prompt_vs_est=round(pt / est, 2) if (pt and est) else "",
                           load_s=round(r["load_s"], 2), prompt_s=round(r["prompt_s"], 2),
                           prompt_tok_s=round(pt / r["prompt_s"], 1) if (pt and r["prompt_s"]) else "",
                           gen_tok_s=round(gt / r["gen_s"], 1) if (gt and r["gen_s"]) else "",
                           ttft_s=round(r["load_s"] + r["prompt_s"], 2), wall_s=round(r["wall_s"], 2),
                           peak_sys_mem_gb=s.peak and round(s.peak, 2),
                           answer=ans.replace("\n", " ")[:200])
            except Exception as e:
                row.update(error=repr(e)[:300])
            row.update(default_n_ctx=n_ctx, runner_mem_gb=runner_mem)
            w.writerow(row); f.flush(); rows.append(row)
            print(f"{qid} rep{rep}: correct={row.get('correct')} prompt_tokens={row.get('prompt_tokens')} "
                  f"wall={row.get('wall_s')}s peak_mem={row.get('peak_sys_mem_gb')}GB {row.get('error', '')}")
    f.close()

    print(f"\n=== {args.label} 汇总 | 默认窗口 n_ctx = {n_ctx} ===")
    for t in ["A", "B", "C"]:
        rs = [r for r in rows if r["test"] == t and not r.get("error")]
        if not rs: continue
        med = lambda k: statistics.median([r[k] for r in rs if isinstance(r.get(k), (int, float))] or [0])
        print(f"{t}: 正确 {sum(r['correct'] for r in rs)}/{len(rs)} | 实际输入 token 中位数 {med('prompt_tokens')} | "
              f"首字延迟 {med('ttft_s')}s | 生成 {med('gen_tok_s')} tok/s | 整机内存峰值 {max(r['peak_sys_mem_gb'] or 0 for r in rs)} GB")
    print(f"默认值原始信息已存到 defaults_{args.label}.json")


if __name__ == "__main__":
    main()
