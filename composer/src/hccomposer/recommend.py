"""Hardware-aware engine recommendations.

`probe_host` names the silicon; the matrix below names the engines our
receipts, Tier-1 smoke CI and upstream-published measurements rank
fastest per (hardware class, model family) pair. `recommend` compares
that matrix against the engines discovery actually sees and reports
what would be materially faster — it never installs anything itself;
`splice engines install` is the explicit opt-in for that.

Evidence labels, most to least authoritative:

- "receipt"  — a parity/benchmark receipt in this repo
- "tier1"    — Tier-1 in layer-splice/ENGINE-MATRIX.md (live smoke CI)
- "upstream" — the engine's own published numbers; not our measurement
"""

from __future__ import annotations

import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from hccomposer.hardware import HostInventory

Evidence = Literal["receipt", "tier1", "upstream"]
Kind = Literal["brew", "pip", "manual"]

# The hint only names a number we stand behind: a quantified gain of at
# least this ratio in the matrix. Qualitative "faster" rows list under
# `engines recommend` but stay silent at startup.
MATERIAL_GAIN = 1.3

INSTALL_TIMEOUT_S = 900
PROBE_WAIT_S = 20.0


@dataclass(frozen=True)
class InstallSpec:
    """One engine's opt-in install path.

    kind="manual" prints pinned upstream steps and refuses to run them —
    there is no silent path. brew/pip steps run through the package
    manager, whose own integrity checks cover the payload; a future
    direct-download kind carries a pinned sha256 for the same reason.
    `launch` is the serve command the user runs afterwards; `verify_port`
    is where a self-started server answers for the re-profile probe.
    """

    kind: Kind
    commands: tuple[tuple[str, ...], ...] = ()
    manual_steps: tuple[str, ...] = ()
    launch: str = ""
    verify_port: int | None = None
    notes: str = ""


@dataclass(frozen=True)
class EngineInfo:
    family: str
    title: str
    license: str
    upstream: str
    install: InstallSpec | None
    model_families: tuple[str, ...]
    note: str = ""


@dataclass(frozen=True)
class RankedEngine:
    family: str
    reason: str
    evidence: Evidence
    gain: float | None = None  # expected speedup vs the portable baseline
    gain_scope: str = ""       # what the number covers, e.g. "long-prompt prefill"


@dataclass(frozen=True)
class HwClass:
    cls: str            # apple-silicon, apple-silicon-linux, nvidia-cuda, ...
    chip: str           # human label: "Apple M4 Pro", "NVIDIA GB10 (sm_121)"
    accel_note: str = ""
    gen: str = ""       # gpu generation key into the rank matrix: blackwell, ampere, ...


@dataclass(frozen=True)
class Recommendation:
    engine: str
    title: str
    model_family: str
    reason: str
    evidence: Evidence
    gain: float | None
    gain_scope: str
    installable: bool
    install_command: str


# ---------------------------------------------------------------- catalog ---

ENGINE_CATALOG: dict[str, EngineInfo] = {
    "llamacpp": EngineInfo(
        "llamacpp", "llama.cpp", "MIT", "ggml-org/llama.cpp",
        InstallSpec(
            kind="brew",
            commands=(("brew", "install", "llama.cpp"),),
            launch="llama-server -m MODEL.gguf --port 8080",
            verify_port=8080,
            notes="brew covers macOS and Linuxbrew; elsewhere build upstream",
        ),
        ("*",), note="portable baseline on every backend",
    ),
    "omlx": EngineInfo(
        "omlx", "oMLX", "MIT", "jundot/omlx",
        InstallSpec(
            kind="pip",
            commands=(("pipx", "install", "omlx"),),
            launch="omlx serve --model MODEL --port 8234",
            verify_port=8234,
        ),
        ("*",),
        note="continuous batching + paged SSD prefix cache, macOS Metal",
    ),
    "omarchy-mlx": EngineInfo(
        "omarchy-mlx", "mlx-omarchy", "MIT", "mlx-omarchy",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "fork build: clone the mlx-omarchy source, see docs/INSTALL.md",
                "serve: mlx_omarchy serve --model MODEL --port 8085",
            ),
            verify_port=8085,
        ),
        ("*",), note="Vulkan/Honeykrisp + ANE-region paths on Asahi",
    ),
    "mlx-serve": EngineInfo(
        "mlx-serve", "mlx-serve", "MIT", "ddalcu/mlx-serve",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "zig build ls-worker via native/mlx-serve-ls.patch @ 1b323d5f",
                "serve: mlx-serve --model MODEL --port 8080",
            ),
            verify_port=8080,
        ),
        ("qwen3", "qwen35", "qwen3-next", "qwen4exp", "deepseek_v41"),
        note="Tier-1 native Metal; family plugin table serves the Qwen lines + "
             "DeepSeek-V4.1 (ddalcu lossless pack: FP4 experts, FP8 trunk, "
             "288 GB resident + 189 GB Engram streamed from internal SSD; 512 GB Mac)",
    ),
    "vllm": EngineInfo(
        "vllm", "vLLM", "Apache-2.0", "vllm-project/vllm",
        InstallSpec(
            kind="pip",
            commands=(("pipx", "install", "vllm"),),
            launch="vllm serve MODEL --port 8000",
            verify_port=8000,
        ),
        ("*",), note="paged continuous batching; strongest CUDA serving path",
    ),
    "sglang": EngineInfo(
        "sglang", "SGLang", "Apache-2.0", "sgl-project/sglang",
        InstallSpec(
            kind="pip",
            commands=(("pipx", "install", "sglang[all]"),),
            launch="python -m sglang.launch_server --model MODEL --port 8000",
            verify_port=8000,
        ),
        ("*",), note="radix-cached serving; Tier-1 CUDA adapter",
    ),
    "omarchy-ane": EngineInfo(
        "omarchy-ane", "omarchy-ane", "unverified", "omarchy-ane",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "ANE session stack: see engine installation documentation",
                "serve: ane-session --model MODEL --port 8100",
            ),
            verify_port=8100,
        ),
        ("qwen38",), note="ANE MLP assist, bit-exact parity on Asahi H13/T6001",
    ),
    "strata": EngineInfo(
        "strata", "Strata", "MIT", "Niko1221/Strata",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "Build Strata from a reviewed upstream release and verify its checksum",
                "strata launch --family qwen --yes --no-tui",
            ),
            verify_port=8200,
        ),
        ("qwen4exp",), note="qwen4exp CUDA path, parity receipt on GB10",
    ),
    "merlin": EngineInfo(
        "merlin", "Merlin", "Apache-2.0", "existential-birds/merlin",
        None, ("*",), note="target engine in flight — see docs/target-engine-merlin.md",
    ),
    "bare": EngineInfo(
        "bare", "BARE", "Apache-2.0", "thefullctx/bare-engine",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "clone github.com/thefullctx/bare-engine and build with cargo build --release",
                "serve: bare serve MODEL_DIR --fp8-dense --ssd-cache-dir ~/.cache/bare/ssd",
            ),
            verify_port=8080,
        ),
        ("*",),
        note="pure-Rust sm_121a runtime for GB10 (DGX Spark, Ascent GX10); "
             "upstream Qwen4-35B-A3B: 2,429 tok/s 32K cold prefill, 136.4 tok/s code decode",
    ),
    "tensorfold": EngineInfo(
        "tensorfold", "TensorFold", "unverified", "TensorFold",
        InstallSpec(
            kind="manual",
            manual_steps=("Zig 0.17 build via native/tensorfold-ls-partial.patch",),
            verify_port=8400,
        ),
        ("qwen35",), note="Qwen3.5 hybrid family, aarch64 Metal",
    ),
    "tqllm": EngineInfo(
        "tqllm", "tqLLM", "Apache-2.0", "turbo-tan/tqllm",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "git clone https://github.com/turbo-tan/tqllm && cd tqllm",
                "cmake -B build -DTQLLM_BACKEND=auto && cmake --build build -j",
                "serve: tqllm serve --model MODEL --port 8500  (OpenAI-compatible)",
            ),
            verify_port=8500,
        ),
        ("qwen4", "inkling", "gemma", "nemotron-h"),
        note="C++ Metal+CUDA engine; TurboQuant + FITQ 1.0 quant formats",
    ),
    "plasm": EngineInfo(
        "plasm", "Plasm", "MIT", "powderluv/plasm",
        InstallSpec(
            kind="manual",
            manual_steps=(
                "clone github.com/powderluv/plasm and build the bare-metal gfx1201/gfx1151 kernels (NASM toolchain, Linux /dev/kfd)",
                "serve: python3 -I shim/serve/plasm_openai.py --engine $E (OpenAI API on 127.0.0.1:18563)",
            ),
            verify_port=18563,
        ),
        ("qwen3", "qwen4"),
        note="self-evolving bare-metal + /dev/kfd engine for RDNA4 gfx1201 and Strix Halo gfx1151; "
             "PLL hot-swaps profiled kernels in <1 ms; upstream reports 462 tok/s EXL3-INT8 on R9700",
    ),
}

# ---------------------------------------------------------------- matrix ----
# Ranked fastest-first per (hardware class, model family). "*" is the
# fallback row. Every gain number cites its evidence; guesses are banned —
# a row without a defensible number carries gain=None and never prints
# the startup hint.

_MATRIX: dict[str, dict[str, tuple[RankedEngine, ...]]] = {
    "apple-silicon": {
        "deepseek_v41": (
            RankedEngine(
                "mlx-serve", "Tier-1 native Metal engine; runs the ddalcu lossless pack in stock mlx-serve",
                "upstream",
            ),
            RankedEngine(
                "omlx", "continuous batching; oMLX path needs Engram SSD offload on for the 189 GB tables",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "*": (
            RankedEngine(
                "omlx",
                "continuous batching + SSD prefix cache; the measured multi-request winner on Metal",
                "upstream",
            ),
            RankedEngine(
                "tqllm",
                "upstream reports ~1.45x long-prompt prefill on M5 Pro via FFN split to the ANE",
                "upstream", gain=1.45, gain_scope="long-prompt prefill (M5 Pro)",
            ),
            RankedEngine(
                "mlx-serve", "Tier-1 native Metal engine", "tier1",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "moe": (
            RankedEngine(
                "omlx", "continuous batching over Metal; MoE memory-bandwidth efficient",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
    },
    "apple-silicon-linux": {
        "*": (
            RankedEngine(
                "omarchy-mlx", "Vulkan/Honeykrisp build; only Linux-Apple GPU path with parity receipts",
                "receipt",
            ),
            RankedEngine("llamacpp", "Vulkan path", "tier1"),
        ),
    },
    "nvidia-cuda": {
        "*": (
            RankedEngine(
                "vllm", "paged continuous batching; ~2x serving throughput vs llama.cpp on CUDA (upstream benches)",
                "upstream", gain=2.0, gain_scope="batched CUDA serving throughput vs llama.cpp",
            ),
            RankedEngine("sglang", "Tier-1 CUDA adapter", "tier1"),
            RankedEngine(
                "tqllm", "TurboQuant C++ path for Qwen4/Inkling/Gemma/Nemotron-H",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
        "blackwell": (
            RankedEngine(
                "vllm", "paged continuous batching; ~2x serving throughput vs llama.cpp on CUDA (upstream benches)",
                "upstream", gain=2.0, gain_scope="batched CUDA serving throughput vs llama.cpp",
            ),
            RankedEngine("sglang", "Tier-1 CUDA adapter", "tier1"),
            RankedEngine(
                "tqllm", "TurboQuant C++ path for Qwen4/Inkling/Gemma/Nemotron-H",
                "upstream",
            ),
            RankedEngine(
                "bare", "GB10-only pure-Rust sm_121a runtime (DGX Spark, Ascent GX10)",
                "upstream",
            ),
            RankedEngine("llamacpp", "portable baseline", "tier1"),
        ),
    },
    "amd-vulkan": {
        "rdna4": (
            RankedEngine(
                "plasm",
                "bare-metal gfx1201 kernels over /dev/kfd; upstream reports 462 tok/s EXL3-INT8 on R9700",
                "upstream",
            ),
            RankedEngine("llamacpp", "Vulkan fallback", "tier1"),
        ),
        "rdna3.5": (
            RankedEngine(
                "plasm",
                "Strix Halo gfx1151 kernels: QSA long-context, chunked prefill, WMMA GEMM over /dev/kfd",
                "upstream",
            ),
            RankedEngine("llamacpp", "Vulkan fallback", "tier1"),
        ),
        "*": (
            RankedEngine("llamacpp", "only verified engine on RDNA today (Vulkan backend)", "receipt"),
        ),
    },
    "intel-xe": {
        "*": (
            RankedEngine("llamacpp", "Vulkan candidate for Arc Xe; not measured here", "upstream"),
        ),
    },
    "cpu": {
        "*": (
            RankedEngine("llamacpp", "only CPU-verified path", "receipt"),
        ),
    },
}

# --------------------------------------------------------- classification ---

_APPLE_CHIP = re.compile(r"Apple\s+(M\d)(\s+(?:Pro|Max|Ultra))?", re.IGNORECASE)
_NVIDIA_CLASSES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), cls)
    for pat, cls in (
        (r"(RTX\s*50\d|GB10|GB200|B[12]00|sm_12|Blackwell)", "blackwell"),
        (r"(RTX\s*40\d|L40|Ada|sm_89)", "ada"),
        (r"(H[12]00|H800|sm_90|Hopper)", "hopper"),
        (r"(RTX\s*30\d|A10|A40|A100|A800|sm_8[06]|Ampere)", "ampere"),
    )
)
_AMD_CLASSES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), cls)
    for pat, cls in (
        (r"(RX\s*9\d{3}|gfx120|RDNA\s*4)", "rdna4"),
        (r"(Strix\s*Halo|gfx115|RDNA\s*3\.5)", "rdna3.5"),
        (r"(RX\s*7\d{3}|gfx110|RDNA\s*3)", "rdna3"),
    )
)
_INTEL_CLASSES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), cls)
    for pat, cls in (
        (r"(Arc\s*B\d|Battlemage|Xe2)", "xe2"),
        (r"(Arc\s*A\d|Alchemist|Xe)", "xe"),
    )
)

# Model id substring -> family class used by the matrix + tqllm support table.
_MODEL_FAMILIES: tuple[tuple[re.Pattern, str], ...] = tuple(
    (re.compile(pat, re.IGNORECASE), cls)
    for pat, cls in (
        (r"deepseek[-_]?v?4\.1|deepseek[-_]?v?41", "deepseek_v41"),
        (r"nemotron[-_]?h", "nemotron-h"),
        (r"inkling", "inkling"),
        (r"gemma", "gemma"),
        (r"qwen4[-_]?(exp|moe)", "qwen4exp"),
        (r"qwen[-_]?4", "qwen4"),
        (r"qwen[-_]?3\.8", "qwen38"),
        (r"qwen[-_]?3\.5|qwen35", "qwen35"),
        (r"qwen[-_]?3[-_.]?next", "qwen3-next"),
        (r"qwen[-_]?3.*(moe|a\d+b)", "moe"),
        (r"qwen[-_]?3", "qwen3"),
        (r"moe|mixtral|a\d+b[-_]", "moe"),
    )
)


def classify_model(model_id: str) -> str:
    for pat, cls in _MODEL_FAMILIES:
        if pat.search(model_id):
            return cls
    return "*"


def classify_host(inv: HostInventory) -> HwClass:
    """Collapse the probe's accelerator list into one serving class.

    Discrete accelerators outrank the SoC — an RTX host with integrated
    graphics is served by its NVIDIA class, not by 'cpu'."""
    accels = list(inv.accelerators)
    nvidias = [a for a in accels if a.vendor == "nvidia"]
    if nvidias:
        top = nvidias[0]
        gen = next((cls for pat, cls in _NVIDIA_CLASSES if pat.search(top.name)), "nvidia")
        return HwClass("nvidia-cuda", f"NVIDIA {top.name} ({gen})", gen=gen)
    amds = [a for a in accels if a.vendor == "amd" and a.kind == "gpu"]
    if amds:
        gen = next((cls for pat, cls in _AMD_CLASSES if pat.search(amds[0].name)), "amd")
        return HwClass("amd-vulkan", f"AMD {amds[0].name} ({gen})", gen=gen)
    intels = [a for a in accels if a.vendor == "intel" and a.kind == "gpu"]
    if intels:
        gen = next((cls for pat, cls in _INTEL_CLASSES if pat.search(intels[0].name)), "intel")
        return HwClass("intel-xe", f"Intel {intels[0].name} ({gen})")
    apples = [a for a in accels if a.vendor == "apple"]
    if apples or (inv.os == "darwin" and inv.machine == "arm64"):
        chip = ""
        match = _APPLE_CHIP.search(inv.cpu_model or "")
        if match:
            chip = f"Apple {match[0].removeprefix('Apple ').strip()}"
        ane = any(a.kind == "npu" and "Neural Engine" in a.name for a in accels)
        cls = "apple-silicon" if inv.os == "darwin" else "apple-silicon-linux"
        return HwClass(cls, chip or "Apple Silicon",
                       "ANE present" if ane else "no ANE detected")
    return HwClass("cpu", inv.cpu_model or platform.machine() or "generic CPU")


# ------------------------------------------------------------- recommend ----

def _supports(info: EngineInfo, model_family: str) -> bool:
    return "*" in info.model_families or model_family in info.model_families


def recommendations(
    host: HostInventory,
    present_families: Sequence[str],
    model_family: str = "*",
) -> list[Recommendation]:
    """Ranked install candidates: engines absent from `present_families`
    that the matrix ranks above the best one already installed.

    An engine must both rank in the matrix AND be present upstream for
    this hardware class; catalog entries without an install spec or a
    manual spec still recommend — `install` prints their steps."""
    hw = classify_host(host)
    rows = _MATRIX.get(hw.cls, _MATRIX["cpu"])
    ranked = rows.get(model_family) or rows.get("*", ())
    if hw.gen and isinstance(rows.get(hw.gen), tuple):
        # gpu-generation rows (e.g. blackwell) outrank the class's generic row
        gen_ranked = rows.get(hw.gen)
        if not any(r.family in {f.lower() for f in present_families} for r in gen_ranked[:1]):
            ranked = gen_ranked
    present = {f.lower() for f in present_families}
    best_present = next((i for i, r in enumerate(ranked) if r.family in present), len(ranked))
    out: list[Recommendation] = []
    for i, r in enumerate(ranked):
        if r.family in present or i >= max(best_present, 1):
            # already installed, or ranked no better than what is running
            continue
        info = ENGINE_CATALOG.get(r.family)
        if info is None or not _supports(info, model_family):
            continue
        out.append(
            Recommendation(
                engine=r.family,
                title=info.title,
                model_family=model_family,
                reason=r.reason,
                evidence=r.evidence,
                gain=r.gain,
                gain_scope=r.gain_scope,
                installable=info.install is not None and info.install.kind != "manual",
                install_command=f"splice engines install {r.family}",
            )
        )
    return out


def hint_line(recs: Sequence[Recommendation]) -> str | None:
    """The single startup/doctor line — only for a quantified, material
    gain. Use one sentence, the number, the exact next command."""
    for rec in recs:
        if rec.gain is not None and rec.gain >= MATERIAL_GAIN:
            scope = f" on {rec.gain_scope}" if rec.gain_scope else ""
            return (
                f"splice: {rec.title} — {rec.evidence}-reported ~{rec.gain:g}x "
                f"faster{scope} — {rec.install_command}"
            )
    return None


# ---------------------------------------------------------------- install ---

def health_probe(port: int, *, timeout_s: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=timeout_s) as resp:
            return resp.status == 200
    except (OSError, urllib.error.URLError, ValueError):
        return False


def wait_healthy(port: int, wait_s: float, *, probe: Callable[[int], bool] = health_probe,
                 sleep: Callable[[float], None] = time.sleep) -> bool:
    deadline = time.monotonic() + wait_s
    while time.monotonic() < deadline:
        if probe(port):
            return True
        sleep(1.0)
    return probe(port)


def plan_install(family: str) -> dict[str, Any] | None:
    info = ENGINE_CATALOG.get(family)
    if info is None or info.install is None:
        return None
    spec = info.install
    return {
        "engine": family,
        "title": info.title,
        "kind": spec.kind,
        "commands": [list(c) for c in spec.commands],
        "manual_steps": list(spec.manual_steps),
        "launch": spec.launch,
        "verify_port": spec.verify_port,
        "notes": spec.notes,
    }


def run_install(
    family: str,
    *,
    auto: bool,
    dry_run: bool,
    run: Callable[[Sequence[str], float], None] | None = None,
    confirm: Callable[[str], bool] | None = None,
    err=sys.stderr,
) -> tuple[dict[str, Any] | None, int]:
    """Execute an engine's InstallSpec. Never silent: a TTY answers one
    confirm prompt, a non-TTY caller needs --auto-install, --dry-run
    always just prints. Returns (plan, exit_code); plan is None when the
    engine has no install spec at all."""
    spec_plan = plan_install(family)
    if spec_plan is None:
        print(f"splice engines install: unknown engine or no install spec for {family!r}",
              file=err)
        return None, 2
    spec = ENGINE_CATALOG[family].install
    assert spec is not None
    if dry_run:
        spec_plan["dry_run"] = True
        return spec_plan, 0
    if spec.kind == "manual" or not spec.commands:
        steps = spec.manual_steps or ("see upstream docs: " + ENGINE_CATALOG[family].upstream,)
        spec_plan["manual"] = True
        print(f"splice: {spec_plan['title']} has no automated installer — upstream steps:",
              file=err)
        for i, step in enumerate(steps, 1):
            print(f"  {i}. {step}", file=err)
        return spec_plan, 2
    if not auto:
        question = (f"install {spec_plan['title']} via "
                    f"{' + '.join(c[0] for c in spec.commands)}?")
        if confirm is None:
            if not sys.stdin.isatty():
                print("splice engines install: refusing without --auto-install "
                      "(non-interactive)", file=err)
                return spec_plan, 2
            def confirm(q):
                return input(f"{q} [y/N] ").strip().lower() in ("y", "yes")
        if not confirm(question):
            print("splice engines install: declined", file=err)
            return spec_plan, 1
    runner = run or _default_runner
    try:
        for argv in spec.commands:
            runner(argv, INSTALL_TIMEOUT_S)
    except FileNotFoundError:
        print(f"splice engines install: {spec.commands[0][0]!r} not found — "
              f"install the tool first, then re-run "
              f"`splice engines install {family}`", file=err)
        return spec_plan, 3
    except subprocess.TimeoutExpired:
        print(f"splice engines install: {spec.commands[0][0]!r} timed out "
              f"after {INSTALL_TIMEOUT_S:.0f}s — retry or check the network",
              file=err)
        return spec_plan, 4
    return spec_plan, 0


def _default_runner(argv: Sequence[str], timeout_s: float) -> None:
    proc = subprocess.run(
        list(argv), capture_output=True, text=True, timeout=timeout_s, check=False
    )
    if proc.returncode != 0:
        raise RuntimeError(
            f"{' '.join(argv)} exited {proc.returncode}: "
            f"{(proc.stderr or proc.stdout).strip()[:400]}"
        )
