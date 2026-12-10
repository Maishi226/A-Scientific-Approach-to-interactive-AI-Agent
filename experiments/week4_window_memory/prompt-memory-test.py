import csv
import json
import time
import urllib.request
from datetime import datetime
from pathlib import Path
from urllib.error import HTTPError


BASE_URL = "http://127.0.0.1:11434"
WINDOW_SIZE = 16_384
INPUT_PERCENTAGES = [10, 50, 90]

MODELS = [
    "hf.co/unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
    "hf.co/unsloth/gemma-4-12b-it-GGUF:Q4_K_M",
    "qwen3.5:9b",
    "deepseek-r1:14b",
    "gemma4:12b",
    "qwen3.5:4b",
    "llama3.2:3b",
]

# Example: " apple" repeated three times gives " apple apple apple".
PROMPT_UNIT = " apple"

FIELDS = [
    "model",
    "window_size",
    "input_percent",
    "target_tokens",
    "actual_tokens",
    "memory_before_gb",
    "memory_after_gb",
    "error",
]


def request(path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    req = urllib.request.Request(
        BASE_URL + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=1800) as response:
            result = json.load(response)
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Ollama HTTP {exc.code}: {detail}") from exc

    if result.get("error"):
        raise RuntimeError(str(result["error"]))
    return result


def find_model(name):
    for entry in request("/api/ps").get("models", []):
        names = [entry.get("name", ""), entry.get("model", "")]
        if any(value.casefold() == name.casefold() for value in names):
            return entry
    return None


def memory_gb(name):
    entry = find_model(name)
    if entry is None or entry.get("size") is None:
        raise RuntimeError(f"Ollama did not report memory for {name}")
    return round(entry["size"] / 1_000_000_000, 3)


def unload(name):
    if find_model(name) is None:
        return

    request("/api/generate", {
        "model": name,
        "stream": False,
        "keep_alive": 0,
    })

    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if find_model(name) is None:
            return
        time.sleep(0.25)
    raise RuntimeError(f"Timed out waiting for {name} to unload")


def run_test(model, percent):
    target = round(WINDOW_SIZE * percent / 100)
    row = {
        "model": model,
        "window_size": WINDOW_SIZE,
        "input_percent": percent,
        "target_tokens": target,
        "error": "",
    }

    try:
        # Reload for every test so the previous prompt is not cached.
        unload(model)

        options = {
            "num_ctx": WINDOW_SIZE,
            "num_predict": 1,
            "temperature": 0,
        }

        # An empty request loads the model before the test prompt.
        request("/api/generate", {
            "model": model,
            "stream": False,
            "keep_alive": "30m",
            "options": options,
        })
        row["memory_before_gb"] = memory_gb(model)

        result = request("/api/generate", {
            "model": model,
            "prompt": PROMPT_UNIT * target,
            "raw": True,
            "stream": False,
            "keep_alive": "30m",
            "options": options,
        })

        row["actual_tokens"] = result.get("prompt_eval_count")
        row["memory_after_gb"] = memory_gb(model)

        actual = row["actual_tokens"]
        if actual is None:
            row["error"] = "Ollama did not return the input token count"
        elif abs(actual - target) > target * 0.01:
            row["error"] = "Actual token count differs from target by over 1%"

    except Exception as exc:
        row["error"] = str(exc)

    finally:
        try:
            unload(model)
        except Exception as exc:
            row["error"] = " | ".join(
                message for message in [row["error"], f"Unload failed: {exc}"]
                if message
            )

    return row


def main():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output = Path(__file__).resolve().with_name(
        f"prompt_memory_16k_{timestamp}.csv"
    )

    total = len(MODELS) * len(INPUT_PERCENTAGES)
    print(f"CSV file: {output}", flush=True)

    with output.open("x", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=FIELDS)
        writer.writeheader()
        file.flush()

        number = 0
        for model in MODELS:
            for percent in INPUT_PERCENTAGES:
                number += 1
                print(f"[{number}/{total}] {model} | input {percent}%", flush=True)

                row = run_test(model, percent)
                writer.writerow(row)
                file.flush()

                if row.get("memory_after_gb") is not None:
                    print(
                        f"  Input: {row['actual_tokens']} tokens | "
                        f"Before: {row['memory_before_gb']:.3f} GB | "
                        f"After: {row['memory_after_gb']:.3f} GB",
                        flush=True,
                    )
                if row["error"]:
                    print(f"  Note: {row['error']}", flush=True)

    print(f"Finished. Results saved to: {output}")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nStopped. Completed rows are already saved.")