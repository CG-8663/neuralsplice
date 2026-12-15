"""Check every tracked filename, text file and Markdown receipt reference."""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = re.compile(
    r"^From:\s|"
    r"(?<![\d.])(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7]))"
    r"(?:\.\d{1,3}){2}(?!\d)|"
    r"~/(?:\.?venvs|src|scratch)\b|/(?:home|Users)/[\w.-]+(?:/|\b)",
    re.IGNORECASE,
)
RECEIPT = re.compile(r"[\w./-]*receipts/[\w./-]+\.jsonl?\b")


def test_launch_hygiene():
    names = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    tracked = {ROOT / name for name in names if name}
    hits = []
    for path in sorted(tracked):
        name = path.relative_to(ROOT).as_posix()
        if PRIVATE.search(name):
            hits.append(name)
        data = path.read_bytes()
        if b"\0" in data:
            continue
        text = data.decode()
        if path.suffix == ".md":
            for link in RECEIPT.findall(text):
                base = path.parent
                if "receipts" in path.parts and link.startswith("receipts/"):
                    base = next(p.parent for p in path.parents if p.name == "receipts")
                assert (base / link).resolve() in tracked, f"Missing receipt: {name}: {link}"
        for i, line in enumerate(text.splitlines(), 1):
            if match := PRIVATE.search(line):
                hits.append(f"{name}:{i}: {match[0]}")
    assert not hits, '\n' + '\n'.join(hits)


def test_documented_installs_keep_layer_splice_editable():
    # splice-door looks for splice-core and the workers beside its own package
    # (splice_cli.py REPO_SPLICE_CORE, adapters.py NATIVE). A copied install
    # looks in site-packages and never finds what the reader just built.
    names = subprocess.check_output(["git", "ls-files", "*.md"], cwd=ROOT, text=True).splitlines()
    copied = [
        f"{name}:{i}"
        for name in names
        for i, line in enumerate((ROOT / name).read_text().splitlines(), 1)
        if "pip install" in line and "./layer-splice" in line and not re.search(r"-e\s+'?\./layer-splice", line)
    ]
    assert not copied, copied


def test_network_ranges():
    for subnet in ("10.0", "172.16", "172.31", "192.168", "100.64", "100.127"):
        assert PRIVATE.search(subnet + ".0.1:9000")
    for subnet in ("172.15", "172.32", "100.63", "100.128", "192.0"):
        assert not PRIVATE.search(subnet + ".0.1")


def test_personal_paths_and_patch_headers():
    for root in ("home", "Users"):
        assert PRIVATE.search(f"/{root}/example/project")
    assert PRIVATE.search("~/" + "scratch/project")
    assert PRIVATE.search("From: Example <name@example.org>")


def test_external_patch_budget():
    # Upstream the next adapter or retire equivalent patch surface first.
    patches = sorted(ROOT / p for p in subprocess.check_output(["git", "ls-files", "*.patch"], cwd=ROOT, text=True).splitlines())
    assert len(patches) <= 13
    # Budget raised 9700 -> 9932: #31's llama-cuda-verify.patch adds +72 plain
    # delta-net op for ubatches with nothing to replay, +54 a graph arena for
    # single-token decode, and +106 one replay-pending flag that every
    # recurrent graph reuse check reads.
    # Count raised 12 -> 13 and budget 9932 -> 9913: #23's tqllm-ls-overlay.patch
    # adds the tqLLM worker overlay on top of the merged #31/#55 surface.
    # Budget 9913 -> 9960: llama-cuda-verify.patch +47 closes two inexact
    # verify-width paths on Qwen4-exp MoE (mmq-few ids gate, per-column MMVQ).
    # Budget 9960 -> 9961: the splice_q4 proc gate narrows to NVIDIA cc
    # [BLACKWELL, RUBIN) so Rubin/HIP/MUSA never resolve it.
    # Budget 9961 -> 10207, the exact new total over every tracked patch
    # (git ls-files "*.patch"): nano-ls-partial.patch goes from 487 to 733
    # lines (+246) because it now carries the whole partial-forward shim
    # (forwardPartial, transactional rewind, validated KV) in place of the
    # KV-only wiring. Measured total at this commit is 10207.
    # Budget 10207 -> 10231: the per-column MMVQ split moves inside
    # switch_ncols_dst and gates on the actual launch-config divergence
    # (GB10 warp promotion, warp-count mismatch).
    # Budget 10231 -> 10358: the split becomes one fused launch that keeps the
    # ncols_dst==1 warp/rows-per-block/K-stride config per column (verify_cols),
    # plus its dispatcher and the small-K lambda fix. Measured total 10358.
    assert sum(len(path.read_bytes().splitlines()) for path in patches) <= 10358
    for path in patches:
        assert subprocess.check_output(["git", "apply", "--numstat", str(path)], cwd=ROOT).strip(), path
