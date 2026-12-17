"""python3 -m unittest discover tests   (run in the model_rank folder)"""
import json
import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from compare import spearman  # noqa: E402
from quality import quality_core, size_score  # noqa: E402
from speed import speed_factor  # noqa: E402


class Formula(unittest.TestCase):
    def test_size_score(self):
        self.assertAlmostEqual(size_score(8), 4.2 * 3 + 9)
        self.assertEqual(size_score(1000), 35.0)          # capped
        self.assertAlmostEqual(size_score(0.1), size_score(0.5))  # floor at 0.5B

    def test_quality_direct(self):
        # gemma4:12b by hand: (53.6 x 0.62 + size(11.96)) x (1 - 0.05) x 1
        q = quality_core(53.6, "direct", 11.96, 0.05)
        self.assertAlmostEqual(q, (53.6 * 0.62 + 4.2 * math.log2(11.96) + 9) * 0.95)

    def test_quality_discounts(self):
        self.assertAlmostEqual(quality_core(50, "line_interp", 8, 0), (50 * 0.40 + size_score(8)) * 0.78)
        self.assertAlmostEqual(quality_core(None, "none", 8, 0), size_score(8) * 0.55)

    def test_speed_floor(self):
        self.assertEqual(speed_factor(30), 1.0)            # no bonus above the floor
        self.assertEqual(speed_factor(8), 1.0)
        self.assertAlmostEqual(speed_factor(2), 0.25)      # 2/8, linear
        self.assertEqual(speed_factor(None), 1.0)

    def test_spearman(self):
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)


class Output(unittest.TestCase):
    """Checks on output/rankings.json (run rank.py first)."""

    @classmethod
    def setUpClass(cls):
        p = ROOT / "output" / "rankings.json"
        if not p.exists():
            raise unittest.SkipTest("output/rankings.json missing: run rank.py")
        cls.d = json.loads(p.read_text())

    def test_score_not_above_quality(self):
        for rows in self.d["profiles"].values():
            for r in rows:
                self.assertLessEqual(r["score"], round(r["quality"], 1) + 0.05, r["model"])

    def test_old_models_discounted(self):
        old = json.loads((ROOT / "data" / "old_models.json").read_text())
        names = {n.lower() for n in old["models"]}
        hit = set()
        for name, q in self.d["quality"].items():
            if (q["matched"] or "").lower() in names:
                hit.add(q["matched"].lower())
                self.assertAlmostEqual(q["benchmark"], q["benchmark_before_discount"] * old["factor"], delta=0.06)
            else:
                self.assertNotIn("old_model_factor", q, name)
        self.assertEqual(hit, names)                      # every listed model is really used

    def test_sorted_and_ranked(self):
        for rows in self.d["profiles"].values():
            self.assertEqual([r["rank"] for r in rows], list(range(1, len(rows) + 1)))
            self.assertEqual([r["score"] for r in rows], sorted((r["score"] for r in rows), reverse=True))

    def test_no_evidence_not_ranked(self):
        none = {k for k, q in self.d["quality"].items() if q["evidence"] == "none"}
        self.assertTrue(none)
        for prof, rows in self.d["profiles"].items():
            self.assertFalse(none & {r["model"] for r in rows}, prof)
            self.assertTrue({r["model"] for r in self.d["unranked"][prof]} <= none)

    def test_base_model_option_b(self):
        q = self.d["quality"]["deepseek-r1:8b"]
        self.assertEqual(q["evidence"], "base_model")
        self.assertEqual(q["matched"], "Qwen/Qwen3-8B")

    def test_release_ollama_serves(self):
        # looked up by hf_name, not llmfit's older release (4k / v01)
        self.assertEqual(self.d["quality"]["phi3"]["matched"], "microsoft/Phi-3-mini-128k-instruct")
        self.assertEqual(self.d["quality"]["phi3:14b"]["matched"], "microsoft/Phi-3-medium-128k-instruct")
        self.assertEqual(self.d["quality"]["command-r"]["evidence"], "none")

    def test_real_quant_type(self):
        q = self.d["quality"]["qwen3.5:4b"]          # MLX build, registry says nvfp4
        self.assertEqual(q["quant"], "NVFP4")
        self.assertNotEqual(q["quant_source"], "inferred from size")

    def test_mixed_precision_mlx(self):
        q = self.d["quality"]["qwen3.5:9b"]          # MLX build, NVFP4 + MXFP8 layers (ModelOpt)
        self.assertEqual(q["quant"], "MLX")
        self.assertEqual(q["quant_penalty"], 0.05)

    def test_small_model_below_gemma(self):
        for rows in self.d["profiles"].values():
            rk = {r["model"]: r["rank"] for r in rows}
            if "qwen3.5:0.8b" in rk and "gemma4:12b" in rk:
                self.assertGreater(rk["qwen3.5:0.8b"], rk["gemma4:12b"])


if __name__ == "__main__":
    unittest.main()
