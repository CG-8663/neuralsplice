import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
CUDA = Path("layer-splice/receipts/2026-12-13-public-cuda-14b.json")
X32 = Path("xkv-bridge/receipts/2026-12-13-public-32b-vulkan.json")
X14 = Path("xkv-bridge/receipts/2026-12-13-public-14b-radv.json")
FROZEN3 = Path("receipts/2026-12-14-gap1b-frozen3-5090/frozen3.json")
GAP2C_DIR = Path("layer-splice/receipts/2026-12-14-gap2c-qwen4-specsplit")
SAMEHOST = Path("xkv-bridge/receipts/2026-12-14-xkv-samehost-16k-48k.json")
HELDOUT = Path("layer-splice/receipts/2026-12-13-neural-reflex-5090-heldout.json")
MARGINVETO = Path("layer-splice/receipts/margin-veto-eval.json")
SPLITVERIFY = Path("layer-splice/receipts/2026-12-14-qwen4-split-verify/results.json")
SPLIT5060 = Path("receipts/2026-12-14-rtx5060ti-qwen4-split-verify/summary.json")
PROOF2 = Path(
    "receipts/2026-12-14-rtx5060ti-qwen4-split-verify/panel3-summary.json"
)
PROOF2HELDOUT = Path(
    "receipts/2026-12-14-rtx5060ti-qwen4-split-verify/heldout-summary.json"
)
PROOF3 = Path("receipts/2026-12-15-frozen4q3c-rows.jsonl")
PAPER = "Before\n% BEGIN RECEIPT TABLES\nstale\n% END RECEIPT TABLES\nAfter\n"


class PaperSyncTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "scripts/sync_paper_tables.py"
        self.script.parent.mkdir()
        source = ROOT / "scripts/sync_paper_tables.py"
        if source.exists():
            shutil.copyfile(source, self.script)
        for receipt in (CUDA, X32, X14, FROZEN3, SAMEHOST, HELDOUT, MARGINVETO,
                        SPLITVERIFY, SPLIT5060, PROOF2, PROOF2HELDOUT,
                        PROOF3):
            dest = self.root / receipt
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / receipt, dest)
        for i in range(4):
            src = ROOT / GAP2C_DIR / f"hq{i}.json"
            dest = self.root / GAP2C_DIR / f"hq{i}.json"
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
        self.paper = self.root / "paper/neuralsplice.tex"
        self.paper.parent.mkdir()
        self.paper.write_text(PAPER)
        self.pins = self.root / "paper/verified_receipts.json"
        source_pins = ROOT / "paper/verified_receipts.json"
        if source_pins.exists():
            shutil.copyfile(source_pins, self.pins)

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, self.script, *args],
            cwd=self.root.parent,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_regenerate_check_and_keep_gap_rows_pending(self):
        stale = self.cli("--check")
        self.assertNotEqual(stale.returncode, 0)
        self.assertIn("stale", stale.stderr)
        self.assertEqual(self.paper.read_text(), PAPER)
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        generated = self.paper.read_text()
        self.assertTrue(generated.startswith("Before\n% BEGIN RECEIPT TABLES\n"))
        self.assertTrue(generated.endswith("% END RECEIPT TABLES\nAfter\n"))
        self.assertIn("Online bandit & 68.36 & 6/6", generated)
        self.assertIn("Native draft-simple & -- & 4/6", generated)
        self.assertIn("X32 & 18.50 & 89.89 & 29.51 & 6/6", generated)
        self.assertIn("X14 & 31.66 & 29.44 & 36.71 & 6/6", generated)
        self.assertLess(
            generated.index(r"\label{tab:gaps}"), generated.index(r"\label{tab:cuda}")
        )
        for gap in ("1", "2", "3A", "3B"):
            self.assertIn(
                f"Gap {gap} & \\multicolumn{{3}}{{l}}{{\\texttt{{PENDING\\_RECEIPT}}}}",
                generated,
            )
        self.assertIn("16K & 10.26 & 45.23 & 4.4x & exact, 24/24", generated)
        self.assertIn("48K & 41.60 & 251.13 & 6.0x & one tie-flip", generated)
        self.assertIn("Online history & 164.42 & 20/20", generated)
        self.assertIn("net bypass", generated)
        self.assertIn("176/176 bit-identical", generated)
        self.assertIn("5060 Ti & 1.117x (4/4 pairs)", generated)
        self.assertIn("64K & 47.48 & 339.90 & 7.2x", generated)
        self.assertIn(r"\label{tab:proof2}", generated)
        self.assertIn(r"\label{tab:proof3}", generated)
        self.assertEqual(self.cli("--check").returncode, 0)
        self.assertEqual(self.cli().returncode, 0)
        self.assertEqual(self.paper.read_text(), generated)

    def test_tampered_receipt_does_not_replace_the_paper(self):
        with (self.root / CUDA).open("ab") as receipt:
            receipt.write(b"\n")
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("SHA-256 mismatch", result.stderr)
        self.assertEqual(self.paper.read_text(), PAPER)

    def register_gap(self, rows, model="Qwen4-35B-A3B", key="GAP1"):
        path = self.root / "receipts/verified-gap.json"
        path.parent.mkdir(exist_ok=True)
        # This wrapper tests the schema in a temporary directory, not a Qwen4 measurement.
        data = json.dumps({"model": model, "rows": rows}).encode()
        path.write_bytes(data)
        pins = json.loads(self.pins.read_text())
        pins[key] = {
            "path": "receipts/verified-gap.json",
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        self.pins.write_text(json.dumps(pins))

    def matched_quartet(self):
        rows = json.loads((self.root / X32).read_text())["rows"]
        return [
            {**row, "arm": "baseline" if row["arm"] == "cuda" else "candidate"}
            for row in rows
            if row["arm"] in {"cuda", "xkv"}
        ]

    def test_reviewed_quartet_unblocks_only_its_own_row(self):
        self.register_gap(self.matched_quartet())
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn(
            r"\shortstack[l]{Gap 1\\Qwen4-35B-A3B} & 6.92 & 4.34 & 4/4",
            self.paper.read_text(),
        )
        self.assertIn("Gap 2 & \\multicolumn", self.paper.read_text())

    def test_inkling_has_an_independent_headline_slot(self):
        self.register_gap(
            self.matched_quartet(), model="Inkling-2-Mini", key="GAP1_INKLING"
        )
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        paper = self.paper.read_text()
        self.assertIn(
            r"\shortstack[l]{Gap 1\\Inkling-2-Mini} & 6.92 & 4.34 & 4/4", paper
        )
        self.assertIn(r"Gap 1 & \multicolumn{3}{l}{\texttt{PENDING\_RECEIPT}}", paper)
        self.assertLess(
            paper.index(r"\textit{Qwen4 family}"),
            paper.index(r"\textit{Inkling-2-Mini}"),
        )

    def test_review_pin_cannot_bypass_abba_or_full_sequence_checks(self):
        rows = self.matched_quartet()
        rows[0], rows[1] = rows[1], rows[0]
        self.register_gap(rows)
        self.assertIn("ABBA order", self.cli().stderr)
        self.assertEqual(self.paper.read_text(), PAPER)
        rows[0], rows[1] = rows[1], rows[0]
        rows[1]["ids"] = rows[1]["ids"][:-1]
        self.register_gap(rows)
        self.assertIn("token count", self.cli().stderr)
        self.assertEqual(self.paper.read_text(), PAPER)

        rows = self.matched_quartet()
        rows[1]["ids"][0] += 1
        self.register_gap(rows)
        self.assertIn("full-sequence token parity", self.cli().stderr)
        self.assertEqual(self.paper.read_text(), PAPER)

    def test_unmeasured_or_nonpositive_wall_time_refuses_to_write(self):
        for invalid in (0, -1, True, float("nan"), "estimated"):
            with self.subTest(wall_s=invalid):
                rows = self.matched_quartet()
                rows[1]["wall_s"] = invalid
                self.register_gap(rows)
                self.assertIn("positive, finite measured wall_s", self.cli().stderr)
                self.assertEqual(self.paper.read_text(), PAPER)

    def test_positive_subsecond_measurement_is_accepted(self):
        rows = self.matched_quartet()
        rows[1]["wall_s"] = 0.5  # Temporary validation fixture, not a paper result.
        self.register_gap(rows)
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_older_model_cannot_fill_a_qwen4_headline_row(self):
        self.register_gap(self.matched_quartet(), model="Qwen3-32B")
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Qwen4-family", result.stderr)
        self.assertEqual(self.paper.read_text(), PAPER)

    def register_pin(self, payload, key, name="verified-proof.json"):
        path = self.root / "receipts" / name
        path.parent.mkdir(exist_ok=True)
        if isinstance(payload, list):
            data = ("\n".join(json.dumps(r) for r in payload) + "\n").encode()
        else:
            data = json.dumps(payload).encode()
        path.write_bytes(data)
        pins = json.loads(self.pins.read_text())
        pins[key] = {
            "path": f"receipts/{name}",
            "sha256": hashlib.sha256(data).hexdigest(),
        }
        self.pins.write_text(json.dumps(pins))

    def test_proof_slots_pending_then_fill_from_pins(self):
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        generated = self.paper.read_text()
        self.assertIn(r"\label{tab:proof2}", generated)
        self.assertIn(r"\label{tab:proof2heldout}", generated)
        self.assertIn(r"\label{tab:proof3}", generated)
        self.assertEqual(generated.count(r"\texttt{PENDING\_RECEIPT}"), 9)
        self.assertIn("coding & 101.92 & 113.74 & 1.116$\\times$", generated)
        self.assertIn("pooled & 101.77 & 117.51 & 1.155$\\times$", generated)
        self.assertIn("plain + ring control & -- & 99.76", generated)
        self.assertIn("7 measured prompts x 128 tokens", generated)
        self.assertIn("sum-2 ends its turn after one token in stock",
                      generated)
        self.assertIn("The summarization row rests on one measured prompt",
                      generated)
        self.assertIn("coding & 102.83 & 101.67 & 0.989$\\times$", generated)
        self.assertIn("pooled & 101.19 & 106.78 & 1.055$\\times$", generated)
        self.assertIn("plain + ring control & -- & 99.31", generated)
        # hedit-1/hedit-2 decode 79/83 tokens (stock stops early), so
        # the cap must read "up to", not "x 128 tokens" (w71 nit).
        self.assertIn("8 measured prompts x up to 128 tokens", generated)
        self.assertIn("Coding, reasoning sit below plain decode, so the "
                      "every-prompt gate fails", generated)
        self.assertIn("native greedy & 149.7 & --", generated)
        self.assertIn("door t1 & 164.3 & +9.8\\%", generated)
        self.assertIn("door t2 + tier-2 & 160.8 & +7.5\\%", generated)
        self.assertIn("20/24 (domain, rep) groups are token-identical",
                      generated)
        self.assertIn("fired 9 causal overrides", generated)
        self.register_pin(
            {
                "panel": "4 prompts x 128 tokens",
                "target": "test card, sm_120",
                "plain_optout_tok_s": 100.0,
                "splice_default_tok_s": 120.0,
                "plain_default_tok_s": 98.0,
                "plain_default_vs_optout": 0.98,
                "speedup": 1.2,
                "ring_refused": 0,
                "token_parity": "8/8 legs stock-identical",
                "pairs": [{"pair": 1, "speedup": 1.2}],
                "domains": {
                    "coding": {"plain_tok_s": 100.0, "splice_tok_s": 120.0,
                               "speedup": 1.2},
                    "prose": {"plain_tok_s": 50.0, "splice_tok_s": 60.0,
                              "speedup": 1.2},
                },
                "per_prompt": {
                    "code-1": {"plain_s": 1.0, "splice_s": 1.0,
                               "tokens": 128},
                    "prose-1": {"plain_s": 1.0, "splice_s": 1.0,
                                "tokens": 128},
                    "prose-2": {"plain_s": 1.0, "splice_s": 1.0,
                                "tokens": 64},
                    "prose-3": {"plain_s": 0.0, "splice_s": 0.0,
                                "tokens": 0},
                },
            },
            "PROOF2",
            name="proof2.json",
        )
        ids = [3, 5, 7, 11]
        rows = [
            {"leg": 0, "arm": "natorig", "dom": "d1", "rep": 0,
             "wall": 1.0, "tps": 100.0, "ids": ids, "stats": {}},
            {"leg": 0, "arm": "natorig", "dom": "d2", "rep": 0,
             "wall": 1.0, "tps": 100.0, "ids": ids, "stats": {}},
            {"leg": 1, "arm": "t1", "dom": "d1", "rep": 0,
             "wall": 1.0, "tps": 120.0, "ids": ids,
             "stats": {"metacontroller": {"tier2_overrides": 2}}},
            {"leg": 1, "arm": "t1", "dom": "d2", "rep": 0,
             "wall": 1.0, "tps": 120.0, "ids": ids, "stats": {}},
        ]
        self.register_pin(rows, "PROOF3", name="proof3.jsonl")
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        generated = self.paper.read_text()
        self.assertIn("coding & 100.00 & 120.00 & 1.200$\\times$",
                      generated)
        self.assertIn("pooled & 100.00 & 120.00 & 1.200$\\times$",
                      generated)
        self.assertIn("plain + ring control & -- & 98.00", generated)
        # "code" stems do not prefix "coding" -- prompt ownership must
        # use the longest common prefix, not str.startswith (wFW).
        self.assertIn("3 measured prompts x up to 128 tokens", generated)
        self.assertIn("prose-3 produced no stock output and is "
                      "excluded from every rate", generated)
        self.assertIn("The coding row rests on one measured prompt",
                      generated)
        self.assertIn("native greedy & 100.0 & --", generated)
        self.assertIn("door t1 & 120.0 & +20.0\\%", generated)
        self.assertIn("2/2 (domain, rep) groups are token-identical",
                      generated)
        self.assertIn("fired 2 causal overrides", generated)
        self.assertEqual(generated.count(r"\texttt{PENDING\_RECEIPT}"), 9)

    def test_ambiguous_table_anchor_refuses_to_write(self):
        invalid = PAPER + "% BEGIN RECEIPT TABLES\n"
        self.paper.write_text(invalid)
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("table markers", result.stderr)
        self.assertEqual(self.paper.read_text(), invalid)
