import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).absolute().parents[1]
CUDA = "layer-splice/receipts/2026-12-13-public-cuda-14b.json"
X32 = "xkv-bridge/receipts/2026-12-13-public-32b-vulkan.json"
HQ3 = "layer-splice/receipts/2026-12-14-gap2c-qwen4-specsplit/hq3.json"
TABLES = (
    "cuda", "engines", "exact", "frozen3", "gap2c", "gaps", "gb10", "gb10veto",
    "heldout", "panels", "proof3", "summary", "tier2", "verifycost", "verifyrows", "stratawin", "strataspec", "xkv", "xkvlan",
)
PAPER = (
    "\\documentclass{article}\n\\input{receipts}\n\\begin{document}\n"
    "Online lookup reaches \\rv{heldout.lookup} tok/s with $\\gamma=\\const{0.9}$.\n"
    + "".join(f"\\rtab{{{name}}}\n" for name in TABLES)
    + "\\end{document}\n"
)


class PaperSyncTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "scripts/sync_paper_tables.py"
        self.script.parent.mkdir()
        shutil.copyfile(ROOT / "scripts/sync_paper_tables.py", self.script)
        self.pins = self.root / "paper/verified_receipts.json"
        self.pins.parent.mkdir()
        shutil.copyfile(ROOT / "paper/verified_receipts.json", self.pins)
        for pin in json.loads(self.pins.read_text()).values():
            dest = self.root / pin["path"]
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / pin["path"], dest)
        self.paper = self.root / "paper/neuralsplice.tex"
        self.paper.write_text(PAPER)
        self.generated = self.root / "paper/receipts.tex"

    def cli(self, *args):
        return subprocess.run(
            [sys.executable, self.script, *args],
            cwd=self.root.parent,
            capture_output=True,
            text=True,
            check=False,
        )

    def refused(self, message):
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(message, result.stderr)
        self.assertFalse(self.generated.exists())
        self.assertEqual(self.paper.read_text(), PAPER)

    def test_generate_then_check_and_never_touch_the_manuscript(self):
        stale = self.cli("--check")
        self.assertNotEqual(stale.returncode, 0)
        self.assertIn("stale", stale.stderr)
        self.assertFalse(self.generated.exists())
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        generated = self.generated.read_text()
        for name in TABLES:
            self.assertIn(f"\\@namedef{{rt@{name}}}", generated)
        self.assertIn("Online bandit & 68.36 & 6/6", generated)
        self.assertIn("Native draft-simple & -- & 4/6", generated)
        self.assertIn("X32 & 18.50 & 89.89 & 29.51 & 6/6", generated)
        self.assertIn("X14 & 31.66 & 29.44 & 36.71 & 6/6", generated)
        for gap in ("1", "2", "3A", "3B"):
            self.assertIn(
                f"Gap {gap} & \\multicolumn{{3}}{{l}}{{\\texttt{{PENDING\\_RECEIPT}}}}",
                generated,
            )
        self.assertEqual(generated.count(r"\texttt{PENDING\_RECEIPT}"), 8)
        self.assertIn("16K & 10.26 & 45.23 & 4.41$\\times$ & 24/24 IDs", generated)
        self.assertIn("48K & 41.61 & 251.13 & 6.04$\\times$ & 23/24 IDs", generated)
        self.assertIn("64K & 47.48 & 339.90 & 7.16$\\times$ & 4/4 pairs", generated)
        self.assertIn("48K & 110.52 & 8.12 & 0.07$\\times$ & 4/4 pairs", generated)
        self.assertIn("hq3 & 30.88 & 5.99 & 0 & 59/272", generated)
        self.assertIn("Door, bandit + history lookup & 164.42 & +22.4\\% & 20/20", generated)
        # Engines table: every parity cell names its unit, and the Strata row
        # keeps its greedy-parity label so a managed receipt cannot slip in.
        self.assertIn("88/88 legs", generated)
        self.assertIn("72/72 legs", generated)
        self.assertIn("16/16 steps", generated)
        self.assertIn("192/192 IDs", generated)
        self.assertIn("2 engines, 144/144 IDs each", generated)
        self.assertIn("Strata (greedy parity)", generated)
        self.assertIn("hedit-2 & 1.39 & 140/156", generated)
        self.assertIn("pooled & 1.155 & 1.055 & 0.996", generated)
        self.assertIn("Door, Tier 1 & 164.3 & +9.8\\%", generated)
        self.assertIn("DFlash2 drafter & 209.0 & +8.6\\% & 48/48", generated)
        self.assertIn("Lookup 8/8 & 184.9 & $-$3.9\\% & 48/48", generated)
        self.assertIn(
            "GB10, \\texttt{sm\\_121}, \\texttt{Q4\\_K\\_M} & 13.64 & 16.74 & 21.67 & 21.51 & 1.58",
            generated,
        )
        for key, value in (
            ("heldout.lookup", "164.42"),
            ("gb10.pooled", "0.996"),
            ("gb10.yield", "8.7"),
            ("cost.gb10.c4", "1.58"),
            ("xkv.64k.speedup", "7.16"),
            ("xkv.48k.tie.index", "4"),
            ("veto.net", "+23"),
            ("proof3.groups.eog", "4"),
        ):
            self.assertIn(f"\\@namedef{{rv@{key}}}{{{value}}}", generated)
        self.assertEqual(self.cli("--check").returncode, 0)
        self.assertEqual(self.cli().returncode, 0)
        self.assertEqual(self.generated.read_text(), generated)
        self.assertEqual(self.paper.read_text(), PAPER)

    def test_tampered_receipt_writes_nothing(self):
        with (self.root / CUDA).open("ab") as receipt:
            receipt.write(b"\n")
        self.refused("SHA-256 mismatch")

    def test_every_gap2c_prompt_is_pinned(self):
        # hq1-hq3 were once read from the pinned file's directory without a hash.
        with (self.root / HQ3).open("ab") as receipt:
            receipt.write(b"\n")
        self.refused("SHA-256 mismatch")

    def test_manuscript_cannot_state_a_measurement_by_hand(self):
        for literal in ("164.42 tok/s", "72/72 legs", "+22.4\\%", "7$\\times$ faster"):
            with self.subTest(literal=literal):
                self.paper.write_text(PAPER.replace("Online lookup", literal + ". Online lookup"))
                result = self.cli()
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("by hand", result.stderr)
                self.assertFalse(self.generated.exists())

    def test_manuscript_cannot_quote_an_unknown_value_or_table(self):
        self.paper.write_text(PAPER.replace("heldout.lookup", "heldout.imaginary"))
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("unknown \\rv keys: heldout.imaginary", result.stderr)
        self.paper.write_text(PAPER.replace("\\rtab{gb10}\n", ""))
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("never placed: gb10", result.stderr)

    def test_preamble_and_extra_inputs_cannot_carry_numbers(self):
        hidden = PAPER.replace("\\input{receipts}", "\\input{receipts}\n\\newcommand{\\fast}{7.16}")
        self.paper.write_text(hidden)
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("by hand", result.stderr)
        self.paper.write_text(PAPER.replace("\\input{receipts}", "\\input{receipts}\n\\input{more}"))
        result = self.cli()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("may only \\input{receipts}", result.stderr)
        layout = PAPER.replace("\\input{receipts}", "\\input{receipts}\n\\setlength{\\columnsep}{0.25in} % layout")
        self.paper.write_text(layout)
        self.assertEqual(self.cli().returncode, 0)

    def test_transcribed_value_must_occur_in_the_pinned_text(self):
        pins = json.loads(self.pins.read_text())
        pins["COST5060"]["values"]["cost.5060.ms.w4"] = [
            "19.999", "VERIFY_COST width=4 ms_per_batch=19.999",
        ]
        self.pins.write_text(json.dumps(pins))
        self.refused("transcribed value cost.5060.ms.w4 is not in the receipt")

    def test_transcribed_value_must_stand_alone_in_its_anchor(self):
        # 1.625 occurs inside 21.625; it is not a reading of that line.
        pins = json.loads(self.pins.read_text())
        pins["COST5060"]["values"]["cost.5060.ms.w4"] = [
            "1.625", "VERIFY_COST width=4 ms_per_batch=21.625",
        ]
        self.pins.write_text(json.dumps(pins))
        self.refused("transcribed value cost.5060.ms.w4 is not in the receipt")

    def register(self, payload, key, name):
        path = self.root / "receipts" / name
        path.parent.mkdir(exist_ok=True)
        if isinstance(payload, list):
            data = ("\n".join(json.dumps(r) for r in payload) + "\n").encode()
        else:
            data = json.dumps(payload).encode()
        path.write_bytes(data)
        pins = json.loads(self.pins.read_text())
        pins[key] = {"path": f"receipts/{name}", "sha256": hashlib.sha256(data).hexdigest()}
        self.pins.write_text(json.dumps(pins))

    def test_3090_summary_cannot_substitute_for_raw_parity_or_timings(self):
        directory = ROOT / "receipts/2026-12-17-betelgeuse-dflash2-3090"
        summary = json.loads((directory / "summary.json").read_text())
        summary["arms"]["spec_sequential"]["decode_tok_s"] *= 2
        self.register(summary, "BETELGEUSE3090", "summary.json")
        self.refused("BETELGEUSE3090: timing")
        self.register(json.loads((directory / "summary.json").read_text()), "BETELGEUSE3090", "summary.json")
        for error in ("parity", "timing", "length"):
            with self.subTest(error=error):
                seq = json.loads((directory / "seq-run.json").read_text())
                if error == "parity":
                    seq["choices"][0]["text"] = "!" + seq["choices"][0]["text"][1:]
                elif error == "timing":
                    seq["timings"]["predicted_ms"] *= 2
                else:
                    seq["usage"]["completion_tokens"] -= 1
                self.register(seq, "BETELSEQ", "seq.json")
                self.refused("BETELGEUSE3090: " + error)

    def register_gap(self, rows, model="Qwen4-35B-A3B", key="GAP1"):
        # This wrapper tests the schema in a temporary directory, not a Qwen4 measurement.
        self.register({"model": model, "rows": rows}, key, "verified-gap.json")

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
        generated = self.generated.read_text()
        self.assertIn(r"\shortstack[l]{Gap 1\\Qwen4-35B-A3B} & 6.92 & 4.34 & 4/4", generated)
        self.assertIn("Gap 2 & \\multicolumn", generated)

    def test_inkling_has_an_independent_headline_slot(self):
        self.register_gap(self.matched_quartet(), model="Inkling-2-Mini", key="GAP1_INKLING")
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        generated = self.generated.read_text()
        self.assertIn(r"\shortstack[l]{Gap 1\\Inkling-2-Mini} & 6.92 & 4.34 & 4/4", generated)
        self.assertIn(r"Gap 1 & \multicolumn{3}{l}{\texttt{PENDING\_RECEIPT}}", generated)
        self.assertLess(
            generated.index(r"\textit{Qwen4 family}"),
            generated.index(r"\textit{Inkling-2-Mini}"),
        )

    def test_review_pin_cannot_bypass_abba_or_full_sequence_checks(self):
        rows = self.matched_quartet()
        rows[0], rows[1] = rows[1], rows[0]
        self.register_gap(rows)
        self.refused("ABBA order")
        rows[0], rows[1] = rows[1], rows[0]
        rows[1]["ids"] = rows[1]["ids"][:-1]
        self.register_gap(rows)
        self.refused("token count")
        rows = self.matched_quartet()
        rows[1]["ids"][0] += 1
        self.register_gap(rows)
        self.refused("full-sequence token parity")

    def test_unmeasured_or_nonpositive_wall_time_refuses_to_write(self):
        for invalid in (0, -1, True, float("nan"), "estimated"):
            with self.subTest(wall_s=invalid):
                rows = self.matched_quartet()
                rows[1]["wall_s"] = invalid
                self.register_gap(rows)
                self.refused("positive, finite measured wall_s")

    def test_older_model_cannot_fill_a_qwen4_headline_row(self):
        self.register_gap(self.matched_quartet(), model="Qwen3-32B")
        self.refused("Qwen4-family")

    def serving_rows(self, door_ids, first_leg_ids=None):
        """Forward then reverse legs, as the real run: every arm appears twice."""
        native = [3, 5, 7, 11, 2]
        arms = (
            ("natorig", 100.0, native),
            ("spec", 90.0, native),
            ("t1", 120.0, door_ids),
            ("t2", 110.0, door_ids),
        )
        rows = [
            {"leg": leg, "arm": arm, "dom": "d1", "rep": 0, "tps": tps, "ids": ids,
             "stats": {"metacontroller": {"tier2_overrides": leg if arm == "t2" else 0}}}
            for leg, (arm, tps, ids) in enumerate(arms + arms[::-1])
        ]
        if first_leg_ids:
            rows[2]["ids"] = first_leg_ids
        return rows

    def test_serving_run_accepts_only_a_terminal_id_difference(self):
        self.register(self.serving_rows([3, 5, 7, 11]), "PROOF3", "serving.jsonl")
        result = self.cli()
        self.assertEqual(result.returncode, 0, result.stderr)
        generated = self.generated.read_text()
        self.assertIn("Door, Tier 1 & 120.0 & +20.0\\%", generated)
        self.assertIn("\\@namedef{rv@proof3.groups.eog}{1}", generated)
        # Overrides restart with each server: legs 3 and 4 of the advisory arm sum.
        self.assertIn("\\@namedef{rv@proof3.overrides}{7}", generated)
        self.generated.unlink()
        self.register(self.serving_rows([3, 5, 8, 11]), "PROOF3", "serving.jsonl")
        self.refused("arms diverge")
        # A divergence in the first leg of an arm must not hide behind its second leg.
        self.register(
            self.serving_rows([3, 5, 7, 11], first_leg_ids=[3, 5, 8, 11]), "PROOF3", "serving.jsonl"
        )
        self.refused("arms diverge")


if __name__ == "__main__":
    unittest.main()
