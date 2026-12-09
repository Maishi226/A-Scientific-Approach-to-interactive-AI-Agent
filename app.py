"""ctx_tool website: choose the context length for a model you have already downloaded.

Run it on your Mac:
    pip install fastapi uvicorn
    python3 app.py              # opens http://127.0.0.1:8765 in your browser

Everything runs locally: the page talks to this small Python server, which reads your Mac's
hardware and the models Ollama downloaded, and talks to your local Ollama for the speed test.
All the logic lives in web_core.py; this file only exposes it over HTTP.

Options:
    python3 app.py --port 9000      # use another port
    python3 app.py --no-browser     # do not open the browser automatically
"""
import argparse
import json
import threading
import webbrowser
from pathlib import Path
from typing import Optional

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, StreamingResponse
except ImportError:
    raise SystemExit("FastAPI is not installed. Run:  pip install fastapi uvicorn")

import web_core

INDEX = Path(__file__).resolve().parent / "static" / "index.html"

app = FastAPI(title="ctx_tool", docs_url=None, redoc_url=None)


def _parse_levels(levels: str) -> list:
    try:
        return [int(x) for x in levels.split(",") if x.strip()]
    except ValueError:
        raise HTTPException(status_code=400, detail="Lengths must be whole numbers, e.g. 4096,8192,16384.")


@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse(INDEX.read_text(encoding="utf-8"))


@app.get("/api/system")
def api_system():
    try:
        return web_core.system_info()
    except web_core.UserError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/api/models")
def api_models():
    return web_core.list_models()


@app.get("/api/recommend")
def api_recommend(ranker: str = "llmfit"):
    try:
        return web_core.recommend(ranker=ranker)
    except web_core.UserError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/api/plan")
def api_plan(model: str, need: Optional[int] = None, overhead: float = 0.5):
    try:
        return web_core.plan(model, need, overhead)
    except web_core.UserError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.get("/api/bench")
def api_bench(model: str, levels: str = "4096,8192,16384", runs: int = 1, kv_cache: str = "f16",
              output_tokens: int = 128, max_wait: Optional[float] = None):
    events = web_core.bench_events(model, _parse_levels(levels), runs, kv_cache, output_tokens, max_wait=max_wait)
    lines = (json.dumps(event) + "\n" for event in events)
    return StreamingResponse(lines, media_type="application/x-ndjson")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="ctx_tool website (runs locally)")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    try:
        import uvicorn
    except ImportError:
        raise SystemExit("uvicorn is not installed. Run:  pip install fastapi uvicorn")
    url = f"http://127.0.0.1:{args.port}"
    print(f"ctx_tool is running at {url}  (press Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")
