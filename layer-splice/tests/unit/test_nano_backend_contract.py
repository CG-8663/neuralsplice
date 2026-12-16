"""Contract checks for the nanoattention LSP1 backend.

Runs on any host (no Metal, no model): asserts the Zig backend exports
the full ls_engine.h surface it advertises, the manifest only claims
wired capabilities, the ls_kv_desc mirror matches the C header field
order, and the shim patch still provides every extern the backend binds.
One test executes the backend's DRAFT and rewind path against its fake
device; that one needs Zig and skips by name without it.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[2] / "native"
BACKEND = NATIVE / "backends" / "ls_nano.zig"
PATCH = NATIVE / "nano-ls-partial.patch"
HEADER = NATIVE / "ls_engine.h"
LSP1 = NATIVE / "lsp1.h"

REQUIRED_EXPORTS = [
    "ls_engine_open",
    "ls_engine_n_embd",
    "ls_engine_n_vocab",
    "ls_engine_n_owned",
    "ls_engine_forward",
    "ls_engine_last_error",
    "ls_engine_close",
    "ls_engine_capabilities",
]

# cap=<name> supported -> the ls_engine hook that must back it.
CAP_TO_HOOK = {
    "kv_export": "ls_engine_kv_export",
    "kv_import": "ls_engine_kv_import",
    "draft": "ls_engine_draft",
    "verify": "ls_engine_rewind",
}


def _backend():
    return BACKEND.read_text()


def test_required_exports_present():
    src = _backend()
    for name in REQUIRED_EXPORTS:
        assert f"export fn {name}(" in src, f"missing {name}"


def test_declared_caps_are_wired():
    """A 'cap=<x> supported' line with a known hook must export that hook —
    the weak fallback turns EXPORT_KV/DRAFT into a silent no-op, so an
    advertised-but-unwired cap is a lying manifest."""
    src = _backend()
    manifest = src.split("ls_engine_capabilities", 1)[1]
    for cap, state in re.findall(r"cap=(\w+) (\w+(?:\s\(.*?\))?)", manifest):
        hook = CAP_TO_HOOK.get(cap)
        if hook and state.startswith("supported"):
            assert f"export fn {hook}(" in src, (
                f"manifest claims {cap} supported but {hook} is not exported")


def test_absent_caps_not_wired():
    """Every hook-backed cap is declared supported, absent, or stub. An absent
    one is not wired (weak fallback = silent no-op); a stub one may stay wired
    but must not advertise support and must name its managed receipt gate
    (#12960: no silent advertised no-ops)."""
    src = _backend()
    manifest = src.split("ls_engine_capabilities", 1)[1]
    for cap, hook in CAP_TO_HOOK.items():
        declared = re.findall(rf"cap={cap} (supported|absent|stub)", manifest)
        assert declared, f"cap={cap} is neither supported, absent, nor stub"
        if "absent" in declared:
            assert f"export fn {hook}(" not in src, f"manifest declares {cap} absent but {hook} is exported"
        if "stub" in declared:
            note = re.search(rf"cap={cap} stub \(([^)]*)\)", manifest)
            assert note and "receipt" in note.group(1), (
                f"cap={cap} stub must name its managed receipt gate")


def test_kv_desc_mirrors_c_header():
    """The Zig extern struct must match ls_kv_desc field-for-field; the
    mailbox wire format depends on this layout."""
    c = re.search(
        r"typedef struct ls_kv_desc \{(.*?)\} ls_kv_desc;", HEADER.read_text(), re.S)
    assert c, "ls_kv_desc not found in ls_engine.h"
    c_fields = re.findall(r"uint32_t (\w+);", c.group(1))
    z = re.search(r"const ls_kv_desc = extern struct \{(.*?)\};",
                  _backend(), re.S)
    assert z, "ls_kv_desc mirror not found in ls_nano.zig"
    z_fields = re.findall(r"(\w+): u32,", z.group(1))
    assert z_fields == c_fields


def test_dtype_constants_match_lsp1():
    lsp1 = LSP1.read_text()
    for name in ("LSP1_DTYPE_BF16", "LSP1_SEND_LOGITS"):
        m = re.search(rf"#define {name}\s+(\d+)u", lsp1)
        assert m, f"{name} not in lsp1.h"
        z = re.search(rf"const {name}: u32 = {m.group(1)};", _backend())
        assert z, f"{name} constant mismatch vs lsp1.h ({m.group(1)})"


def test_backend_externs_exist_in_shim_patch():
    """Every nano_ls_* extern the backend binds must be defined by the
    shim patch — a rename either side breaks the link, silently on macOS
    only."""
    patch = PATCH.read_text()
    defined = set(re.findall(r"export fn (nano_ls_\w+)\(", patch))
    bound = set(re.findall(r"extern fn (nano_ls_\w+)\(", _backend()))
    missing = bound - defined
    assert not missing, f"backend binds shim functions the patch lacks: {missing}"


def test_patch_is_wellformed_and_pinned(tmp_path):
    # The patch targets the upstream nanoattention tree (build.zig, src/), not
    # this repo: inside the neuralsplice checkout git apply filters the paths
    # against the cwd subdir and reports nothing. Run it in a neutral dir.
    out = subprocess.check_output(
        ["git", "apply", "--numstat", str(PATCH)],
        text=True, cwd=tmp_path).strip()
    assert out, "patch produces no changes"
    text = PATCH.read_text()
    assert "956bd7b" in text and "v0.3.86" in text, \
        "patch header must pin the upstream commit it applies to"

def test_draft_and_rewind_execute_against_the_fake_device():
    """The DRAFT path, executed rather than declared: ls_engine_draft and
    ls_engine_rewind from ls_nano.zig run against the fake shim device in
    backends/test_nano.zig (the draft advances k tokens; the native rewind
    restores the pre-verify state and replays only the accepted ones). The
    lane CI runner has no Zig, so this skips by name there, and a skip is
    not a pass: run `make -C layer-splice/native test-nano` to see it run."""
    if not shutil.which("zig"):
        pytest.skip("zig not on PATH: run `make -C layer-splice/native test-nano`")
    run = subprocess.run(["zig", "test", "-lc", "backends/test_nano.zig"], cwd=NATIVE,
                         text=True, capture_output=True, check=False)
    assert run.returncode == 0, run.stderr[-2000:]
    ran = re.findall(r"\d+/\d+ (test_nano\.test\..*?)\.\.\.OK", run.stdout + run.stderr)
    assert any("draft" in name for name in ran), ran
    assert any("rewind" in name for name in ran), ran
