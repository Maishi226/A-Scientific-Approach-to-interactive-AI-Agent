"""Estimated generation speed (tokens per second) per model and Mac -- only used as a floor.

tok/s = efficiency[runner] x memory bandwidth / bytes read per token

- bytes read per token: the model's weights as Ollama downloads them (weights_gib in ctx_tool's
  models.json). For mixture-of-experts models only the active share is read: weights x active / total.
- bandwidth: the Mac's memory bandwidth from ctx_tool's Mac data (GB/s).
- efficiency: calibrated per runner (llama.cpp, MLX) on Maishi's Apple M4 16 GB (120 GB/s):
  median over the measured models of measured tok/s x bytes read / bandwidth.

The MLX efficiency comes out above 1 (gemma4:12b, qwen3.5:9b): those downloads contain parts that are
not read for every token (vision/audio encoders, per-layer embedding tables), so the weights overstate
the bytes read. The calibration absorbs this, but the spread between models (see calibration() output)
is the uncertainty of the estimate.
"""
from __future__ import annotations

import csv
import statistics

from common import GIB, SPEED_MEASUREMENTS

CALIBRATION_BANDWIDTH_GBPS = 120.0   # Apple M4 (Apple's tech specs: 120GB/s memory bandwidth)
SPEED_FLOOR = 8.0                    # tok/s, whichllm's "usable" speed


def read_bytes(m: dict, active_b: float | None, total_b: float | None) -> float | None:
    w = (m.get("ctx") or {}).get("weights_gib")
    if not w:
        return None
    share = (active_b / total_b) if (active_b and total_b and active_b < total_b) else 1.0
    return w * GIB * share


def calibration(models_by_name: dict) -> dict:
    per_runner: dict[str, list] = {}
    rows = []
    for r in csv.DictReader(open(SPEED_MEASUREMENTS)):
        m = models_by_name[r["size_entry"]]
        rb = read_bytes(m, None, None)          # all measured models are dense
        eff = float(r["median_tok_per_s"]) * rb / (CALIBRATION_BANDWIDTH_GBPS * 1e9)
        per_runner.setdefault(r["runner"], []).append(eff)
        rows.append({"measured": r["measured_model"], "runner": r["runner"], "entry": r["size_entry"],
                     "tok_per_s": float(r["median_tok_per_s"]), "runs": int(r["runs"]),
                     "weights_gib": m["ctx"]["weights_gib"], "efficiency": round(eff, 3)})
    eff = {k: round(statistics.median(v), 3) for k, v in per_runner.items()}
    spread = {k: [round(min(v), 3), round(max(v), 3)] for k, v in per_runner.items()}
    return {"efficiency": eff, "spread": spread, "measurements": rows,
            "bandwidth_gbps": CALIBRATION_BANDWIDTH_GBPS}


def tok_per_s(rb: float | None, runner: str, bandwidth_gbps: float | None, eff: dict) -> float | None:
    if not rb or not bandwidth_gbps:
        return None
    return eff[runner] * bandwidth_gbps * 1e9 / rb


def speed_factor(tps: float | None) -> float:
    """1 at or above the floor; below it tps / floor (linear, so a model at half the floor keeps half its
    score; whichllm's own sqrt was too mild: a 4.8 tok/s model kept 77 %). No bonus."""
    if tps is None:
        return 1.0
    return 1.0 if tps >= SPEED_FLOOR else tps / SPEED_FLOOR
