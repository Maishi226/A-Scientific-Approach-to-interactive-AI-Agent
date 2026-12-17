"""Quality score per model, from real benchmarks (whichllm's merged index) -- hardware independent.

quality = (benchmark x evidence weight + size score) x (1 - quantization penalty) x evidence discount

This is the quality part of whichllm's own formula (whichllm 0.6.10, engine/ranking_score.py,
_compute_quality_score). We keep only that part. Left out on purpose: whichllm's speed bonus,
popularity, source-trust and generation bonuses (small tie-breakers), and its runtime-fit factor
(we only rank models that fit fully on the GPU).

- benchmark: whichllm's merged general score (Artificial Analysis + LiveBench averaged on AA's scale;
  the frozen Open LLM Leaderboard v2 / Chatbot Arena only for models nothing current covers), looked up
  with whichllm's own matcher (lookup_benchmark_evidence) for the HuggingFace name and our GGUF sources.
- models with no evidence that are listed in data/base_models.json inherit the score of the model the
  publisher says they were built from (whichllm's 'base_model' evidence).
- old models of families whichllm does not know (Falcon, EXAONE, Orca 2, ...) get the x0.55 that whichllm gives
  other old models with only frozen-leaderboard scores (data/old_models.json).
- evidence weight / discount: direct 0.62 / x1, variant 0.50, base_model 0.55, line_interp 0.40 / x0.78,
  self_reported 0.30 / x0.55, none 0 / x0.55 (whichllm's values).
- size score: 4.2 x log2(parameters in B) + 9, at most 35 (total parameters, also for MoE).
- quantization penalty: whichllm's table (whichllm's own lookup: GGUF table, then its non-GGUF table,
  default 5 %) for the entry's REAL type from the Ollama registry (data/ollama_quant.json, made by
  tools/fetch_quant.py). Ollama's MLX names are mapped to whichllm's: nvfp4 -> NVFP4, mxfp4 -> MXFP4,
  mxfp8 -> FP8; an MLX build with no file type uses its config.json: the mode (mlx-lm) or the quant_algo
  most layers use (NVIDIA ModelOpt, e.g. NVFP4), else 4 bits -> MLX, 8 bits -> INT8; a config with
  per-layer overrides or several ModelOpt types (mixed precision, e.g. NVFP4 + MXFP8) -> MLX (whichllm's
  value for MLX weights, 5 %).
  Only if the type is unknown: the GGUF type with the closest bytes per weight (weights / parameters),
  marked "inferred from size".
"""
from __future__ import annotations

import gzip
import json
import math

from common import BASE_MODELS, GIB, OLD_MODELS, OLLAMA_QUANT, WHICHLLM_INDEX, import_whichllm, params_b

SOURCE_WEIGHTS = {"direct": 0.62, "base_model": 0.55, "variant": 0.50, "line_interp": 0.40,
                  "self_reported": 0.30, "none": 0.0}
INHERITED = {"variant", "base_model", "line_interp"}
# Quantization types we match the Ollama files against (common GGUF types; exotic ones excluded).
QUANT_CHOICES = ["F16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "Q3_K_M", "Q2_K"]
OLLAMA_TO_WHICHLLM = {"nvfp4": "NVFP4", "mxfp4": "MXFP4", "mxfp8": "FP8"}


def size_score(p_b: float) -> float:
    return min(35.0, 4.2 * math.log2(max(p_b, 0.5)) + 9.0)


def evidence_discount(source: str) -> float:
    if source in ("none", "self_reported"):
        return 0.55
    if source in INHERITED:
        return 0.78
    return 1.0


def quality_core(bench: float | None, source: str, p_b: float, quant_penalty: float) -> float:
    b = min(100.0, bench) * SOURCE_WEIGHTS.get(source, 0.0) if bench and bench > 0 else 0.0
    if not bench or bench <= 0:
        source = "none"
    return (b + size_score(p_b)) * (1.0 - quant_penalty) * evidence_discount(source)


class QualityModel:
    def __init__(self, index_path=WHICHLLM_INDEX):
        bi, bl, qbytes, qpen, installed = import_whichllm()
        self.lookup = bl.lookup_benchmark_evidence
        self.qbytes, self.qpen = qbytes, qpen
        self.real_quant = json.loads(OLLAMA_QUANT.read_text())["models"] if OLLAMA_QUANT.exists() else {}
        self.whichllm_installed = installed
        if not index_path.exists():
            raise SystemExit(f"{index_path.name} missing: run python3 tools/fetch_whichllm_index.py (see README.md)")
        idx = json.load(gzip.open(index_path))
        self.index_built_at = idx.get("built_at")
        self.index_sources = idx.get("sources")
        self.scores = idx["benchmark_scores"]
        self.ci, self.line = bi.build_score_index(self.scores)
        self.buckets = bi.build_line_bucket_index(self.scores)
        self.names = bi.build_score_name_index(self.scores)
        self.index_models = {m["id"].lower(): m for m in idx["models"]}
        self.base_models = json.loads(BASE_MODELS.read_text())["models"] if BASE_MODELS.exists() else {}

        old = json.loads(OLD_MODELS.read_text())
        self.old_factor = float(old["factor"])
        self.old_models = {name.lower() for name in old["models"]}

    def penalty(self, qtype: str) -> float:
        """whichllm's own lookup (engine/quantization.py quant_quality_penalty)."""
        table = self.qpen["table"]
        key = self.qpen["key"](qtype, table)
        if key in table:
            return float(table[key])
        return float(self.qpen["non_gguf"].get(qtype, 0.05))

    def quant(self, name: str, weights_gib: float | None, p_b: float | None) -> tuple[str | None, float, str]:
        rec = self.real_quant.get(name) or {}
        ft = (rec.get("file_type") or "").strip()
        mq = rec.get("mlx_quantization") or {}
        qtype = None
        if ft:
            qtype = OLLAMA_TO_WHICHLLM.get(ft.lower(), ft.upper())
        elif mq and (mq.get("per_layer") or mq.get("quant_algo") == "MIXED"):
            qtype = "MLX"          # mixed precision: whichllm's value for MLX weights
        elif mq:
            mode = str(mq.get("mode") or mq.get("quant_algo") or "").lower()
            if mode in OLLAMA_TO_WHICHLLM:
                qtype = OLLAMA_TO_WHICHLLM[mode]
            elif mq.get("bits") == 4:
                qtype = "MLX"
            elif mq.get("bits") == 8:
                qtype = "INT8"
        if qtype:
            return qtype, self.penalty(qtype), rec.get("source") or "data/ollama_quant.json"
        if not weights_gib or not p_b:
            return None, 0.0, "unknown"
        bpw = weights_gib * GIB / (p_b * 1e9)
        q = min(QUANT_CHOICES, key=lambda k: abs(self.qbytes[k] - bpw))
        return q, self.penalty(q), "inferred from size"

    @staticmethod
    def candidates(m: dict) -> list[str]:
        """Names to look a model up by. hf_name is the release Ollama really serves (checked by
        verify_models.py). llmfit's name and its GGUF repos are added only when they are the same release
        (the organisation may differ, e.g. CohereForAI -> CohereLabs); for command-r and phi3 / phi3:14b
        they belong to an older release (v01, 4k) and would give that release's score."""
        hf = m.get("hf_name") or m["name"]
        same = m["name"].split("/")[-1].lower() == hf.split("/")[-1].lower()
        return [hf] + ([m["name"]] + list(m.get("gguf_sources") or []) if same else [])

    def evidence(self, m: dict, p_b: float | None):
        """Best evidence over the HuggingFace name and our GGUF source repos (highest confidence)."""
        cands = self.candidates(m)
        name = cands[0]
        best = None
        for cand in dict.fromkeys(cands):
            ev = self.lookup(cand, name if cand != name else None, self.scores, ci_index=self.ci,
                             line_index=self.line, line_bucket_index=self.buckets, actual_params_b=p_b,
                             name_index=self.names)
            if ev.score is not None and (best is None or ev.confidence > best[2]):
                best = (float(ev.score), ev.source, float(ev.confidence), cand)
        bkey = next((c for c in (name, m["name"]) if c in self.base_models), None)
        if best is None and bkey:                              # option B: inherit the stated base's score
            base = self.base_models[bkey]["base"]
            bscore = self.scores.get(base, self.ci.get(base.lower()))
            if bscore is not None:
                return (float(bscore), "base_model", 0.60, base)
        return best or (None, "none", 0.0, None)

    def active_params_b(self, m: dict, manual: dict) -> tuple[float | None, str]:
        for cand in self.candidates(m):
            im = self.index_models.get(cand.lower())
            if im and im.get("is_moe") and im.get("parameter_count_active"):
                return im["parameter_count_active"] / 1e9, f"whichllm index ({im['id']})"
        if m["name"] in manual:
            return manual[m["name"]]["active_b"], manual[m["name"]]["source"]
        return None, "dense"

    def score(self, m: dict) -> dict:
        p_b = params_b(m.get("parameter_count"))
        c = m.get("ctx") or {}
        bench, source, conf, matched = self.evidence(m, p_b)
        factor = self.old_factor if bench is not None and (matched or "").lower() in self.old_models else 1.0
        raw = bench
        if factor != 1.0:
            bench = round(bench * factor, 1)               # rounded like whichllm's own discount
        qtype, qpen, qsrc = self.quant(m["ollama_name"], c.get("weights_gib"), p_b)
        q = quality_core(bench, source, p_b or 0.5, qpen)
        extra = {} if factor == 1.0 else {"benchmark_before_discount": round(raw, 2), "old_model_factor": factor}
        return {**extra, "quality": round(q, 2), "benchmark": None if bench is None else round(bench, 2),
                "evidence": source, "confidence": round(conf, 2), "matched": matched,
                "params_b": p_b, "quant": qtype, "quant_source": qsrc, "quant_penalty": qpen,
                "size_score": round(size_score(p_b or 0.5), 2)}
