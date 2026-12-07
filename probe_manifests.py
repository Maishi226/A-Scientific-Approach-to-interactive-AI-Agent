#!/usr/bin/env python3
"""探针: 看看"只看模型清单(manifest)能不能判断出 runner"。

不需要联网, 也不需要 Ollama 在运行。它读的是你电脑上 ~/.ollama/models/manifests 里已经下载的清单。
对 Ollama 官方库里的模型, 这份清单和服务器上的是同一份, 所以这里能判断, 联网时也能判断。

做的事:
  1. 列出本机每个模型的清单: 有哪些文件(层)、各多大、config 小文件里写了什么
  2. 按清单猜 runner (gguf -> llamacpp, safetensors -> mlx)
  3. 如果当前文件夹有 ctx_calibration_summary.csv, 就和我们实测的 runner 对比

用法:
    python3 probe_manifests.py
    python3 probe_manifests.py qwen gemma        # 只看名字里包含这些字样的模型
把终端输出整段贴给我。
"""
import csv
import json
import os
import sys
from pathlib import Path

GIB = 1024 ** 3
ROOT = Path(os.environ.get("OLLAMA_MODELS") or Path.home() / ".ollama" / "models").expanduser()


def list_manifests():
    base = ROOT / "manifests"
    if not base.exists():
        sys.exit(f"找不到 {base}。如果你改过模型保存位置, 请设置环境变量 OLLAMA_MODELS。")
    for p in sorted(base.rglob("*")):
        if not p.is_file():
            continue
        parts = p.relative_to(base).parts          # 如 registry.ollama.ai / library / qwen3.5 / 9b
        host, rest, tag = parts[0], parts[1:-1], parts[-1]
        if host == "registry.ollama.ai":
            rest = rest[1:] if rest and rest[0] == "library" else rest
            name = "/".join(rest)
        else:
            name = "/".join((host, *rest))
        yield f"{name}:{tag}", p


def read_blob(digest: str, limit: int = 65536):
    f = ROOT / "blobs" / digest.replace(":", "-")
    if not f.exists() or f.stat().st_size > limit:
        return None
    try:
        return json.loads(f.read_bytes())
    except Exception:
        return None


def guess_runner(layers, config) -> str:
    fmt = str((config or {}).get("model_format", "")).lower()
    names = [str(l.get("name", "")) for l in layers]
    types = [str(l.get("mediaType", "")) for l in layers]
    if fmt in ("gguf", "ggml"):
        return "llamacpp"
    if fmt in ("safetensors", "mlx"):
        return "mlx"
    if any(n.endswith(".safetensors") or n == "config.json" for n in names):
        return "mlx"
    if any(t.endswith("image.model") for t in types):
        return "llamacpp (只是猜: 有 model 层, 但 config 里没写格式)"
    return "unknown"


def known_runners() -> dict:
    try:
        with open("ctx_calibration_summary.csv", newline="") as f:
            return {r["model"]: r["runner"] for r in csv.DictReader(f)}
    except FileNotFoundError:
        return {}


def main():
    filters = [a.lower() for a in sys.argv[1:]]
    known = known_runners()
    print(f"模型目录: {ROOT}\n")
    for name, path in list_manifests():
        if filters and not any(f in name.lower() for f in filters):
            continue
        try:
            m = json.loads(path.read_bytes())
        except Exception as e:
            print(f"[{name}] 清单读不了: {e}\n")
            continue
        layers = m.get("layers", [])
        config = read_blob(m.get("config", {}).get("digest", "")) if m.get("config") else None
        guess = guess_runner(layers, config)
        print(f"[{name}]")
        for l in layers:
            kind = str(l.get("mediaType", "")).replace("application/vnd.ollama.image.", "")
            label = f"{kind}" + (f" ({l['name']})" if l.get("name") else "")
            print(f"    层: {label:<40} {l.get('size', 0) / GIB:8.3f} GiB")
        print(f"    config 内容: {json.dumps(config, ensure_ascii=False)[:300] if config else '(没读到)'}")
        line = f"    按清单猜的 runner: {guess}"
        if name in known:
            ok = guess.startswith(known[name])
            line += f"   | 实测 runner: {known[name]}  {'✅ 一致' if ok else '❌ 不一致'}"
        print(line + "\n")


if __name__ == "__main__":
    main()
