"""End-to-end coverage for cross-engine auto-install.

Drives `splice engines install` and the recommendation matrix across the
OS axis (linux / darwin / windows) and the 16-512 GB memory tiers: a
blocked install must print the actionable upstream path, a missing
installer tool must name itself and how to get it, and a failed command
returns an exit code instead of a traceback up through `splice init`.
"""

import io
import json
import platform
import shutil
import subprocess

import pytest

from hccomposer import cli, recommend
from hccomposer.hardware import Accelerator, HostInventory

NOW = "2026-12-13T00:00:00+00:00"
GB = 1 << 30


def host(os="darwin", machine="arm64", cpu="Apple M4 Pro", ram_gb=None, accels=()):
    return HostInventory(
        hostname="t", os=os, os_release="x", machine=machine,
        cpu_model=cpu, cpu_count=12,
        ram_bytes=ram_gb * GB if ram_gb is not None else None,
        accelerators=tuple(accels), notes=(), probed_at=NOW,
    )


def gpu(vendor, name, driver="x"):
    return Accelerator(kind="gpu", vendor=vendor, name=name, driver=driver)


def apple(ram_gb=None):
    return host(ram_gb=ram_gb,
                accels=(gpu("apple", "Apple M4 Pro"),))


def run_ok(commands):
    """A runner that records argv and exits 0 for every command."""
    ran = []

    def record(argv, _timeout):
        ran.append(list(argv))

    return record, ran


# ------------------------------------------------------- run_install gates ---

@pytest.mark.parametrize("system,engine", [
    ("windows", "ollama"),     # brew spec, no Windows Homebrew
    ("windows", "vllm"),       # upstream wheels are Linux-only
    ("darwin", "vllm"),
    ("darwin", "sglang"),
    ("linux", "sushi"),        # macOS 26.2+/M1+ only
    ("linux", "mlx-serve"),    # Metal engine
    ("linux", "omlx"),
])
def test_platform_blocked_spec_prints_upstream_path(system, engine):
    err = io.StringIO()
    record, ran = run_ok(())
    plan, rc = recommend.run_install(
        engine, auto=True, dry_run=False, system=system, run=record, err=err)
    assert rc == 2 and plan is not None
    assert plan["platform_blocked"] == system
    assert ran == []  # nothing executed on an unsupported OS
    text = err.getvalue()
    assert "automated install" in text and "upstream" in text.lower()
    # every blocked spec must still name a usable next step
    assert "  1. " in text


@pytest.mark.parametrize("system,engine", [
    ("darwin", "ollama"), ("linux", "ollama"), ("darwin", "llamacpp"),
    ("windows", "llamacpp"),
    ("linux", "vllm"), ("linux", "sglang"), ("darwin", "sushi"),
    ("darwin", "omlx"), ("darwin", "mlx-serve"),
])
def test_covered_platform_runs_every_command(system, engine):
    record, ran = run_ok(())
    plan, rc = recommend.run_install(
        engine, auto=True, dry_run=False, system=system,
        which=lambda tool: f"/opt/homebrew/bin/{tool}", run=record,
        err=io.StringIO())
    assert rc == 0
    assert ran == plan["commands"]
    assert len(ran) == len(plan["commands"]) > 0


def test_missing_tool_names_it_and_the_fix():
    err = io.StringIO()
    record, ran = run_ok(())
    plan, rc = recommend.run_install(
        "vllm", auto=True, dry_run=False, system="linux",
        which=lambda tool: None, run=record, err=err)
    assert rc == 3 and plan["missing_tools"] == ["pipx"]
    text = err.getvalue()
    assert "'pipx' not found" in text
    assert "python3 -m pip install --user pipx" in text
    assert "splice engines install vllm" in text  # the exact retry
    assert ran == []


def test_missing_brew_hint_points_at_homebrew():
    err = io.StringIO()
    _, rc = recommend.run_install(
        "ollama", auto=True, dry_run=False, system="darwin",
        which=lambda tool: None, err=err)
    assert rc == 3
    assert "'brew' not found" in err.getvalue() and "brew.sh" in err.getvalue()


def test_missing_tool_at_exec_time_still_names_the_binary():
    def boom(_argv, _timeout):
        raise FileNotFoundError(2, "No such file or directory", "brew")

    plan, rc = recommend.run_install(
        "ollama", auto=True, dry_run=False, system="darwin",
        which=lambda tool: "/usr/bin/" + tool, run=boom, err=io.StringIO())
    assert rc == 3 and plan["missing_tools"] == ["brew"]


def test_timeout_names_the_failing_command():
    def boom(argv, timeout):
        raise subprocess.TimeoutExpired(cmd=list(argv), timeout=timeout)

    err = io.StringIO()
    _, rc = recommend.run_install(
        "ollama", auto=True, dry_run=False, system="darwin",
        which=lambda tool: "/usr/bin/" + tool, run=boom, err=err)
    assert rc == 4
    assert "'brew' timed out" in err.getvalue()
    assert f"{recommend.INSTALL_TIMEOUT_S:.0f}s" in err.getvalue()


def test_nonzero_exit_returns_code_never_raises():
    """Regression: a failed `brew install` used to escape run_install and
    crash `splice init --install` with a traceback (onboard.py caller)."""
    def boom(argv, _timeout):
        raise RuntimeError(f"{' '.join(argv)} exited 1: bottle missing")

    err = io.StringIO()
    plan, rc = recommend.run_install(
        "ollama", auto=True, dry_run=False, system="darwin",
        which=lambda tool: "/usr/bin/" + tool, run=boom, err=err)
    assert rc == 5 and plan is not None
    assert "bottle missing" in err.getvalue()


def test_declined_confirm_changes_nothing():
    record, ran = run_ok(())
    plan, rc = recommend.run_install(
        "ollama", auto=False, dry_run=False, system="darwin",
        confirm=lambda _q: False, run=record, err=io.StringIO())
    assert rc == 1 and ran == [] and plan is not None


# ------------------------------------------------- host-aware installable ---

def test_installable_is_host_platform_aware():
    win = host(os="windows", machine="AMD64", cpu="Ryzen",
               accels=(gpu("nvidia", "NVIDIA GeForce RTX 4090"),))
    recs = recommend.recommendations(win, [])
    assert recs  # ranking still answers on Windows
    by_engine = {r.engine: r for r in recs}
    assert by_engine["llamacpp"].installable  # Windows winget install spec
    assert all(not r.installable for r in recs if r.engine != "llamacpp")

    linux = host(os="linux", machine="x86_64", cpu="Xeon",
                 accels=(gpu("nvidia", "NVIDIA GeForce RTX 4090"),))
    recs = recommend.recommendations(linux, [])
    assert recs[0].engine == "vllm" and recs[0].installable


# ----------------------------------------------------------- memory tiers ---

def test_memory_tier_drops_unloadable_pack_rows():
    # The DeepSeek-V4.1 lossless pack is ~477 GB of weights: a 16 GB Mac
    # must not be told mlx-serve will run it.
    small = recommend.recommendations(apple(ram_gb=16), [], "deepseek_v41")
    engines = {r.engine for r in small}
    assert "mlx-serve" not in engines and "omlx" not in engines
    assert "llamacpp" in engines  # the portable baseline stays

    # Middle tier: Engram-offloaded oMLX fits a 384 GB host, the 500 GB
    # resident path does not.
    mid = recommend.recommendations(apple(ram_gb=384), [], "deepseek_v41")
    engines = {r.engine for r in mid}
    assert "omlx" in engines and "mlx-serve" not in engines

    big = recommend.recommendations(apple(ram_gb=512), [], "deepseek_v41")
    assert "mlx-serve" in {r.engine for r in big}


def test_unknown_ram_never_gates():
    recs = recommend.recommendations(apple(ram_gb=None), [], "deepseek_v41")
    assert "mlx-serve" in {r.engine for r in recs}


# ------------------------------------------------------------- CLI e2e ------

def test_engines_install_cli_dry_run(capsys):
    rc = cli.main(["engines", "install", "vllm", "--dry-run"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["engine"] == "vllm" and out["dry_run"] is True
    assert out["platforms"] == ["linux"]


def test_engines_install_cli_blocked_on_windows(monkeypatch, capsys):
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    rc = cli.main(["engines", "install", "ollama", "--auto-install"])
    assert rc == 2
    plan = json.loads(capsys.readouterr().out)
    assert plan["platform_blocked"] == "windows"


def test_engines_install_cli_missing_tool_hint(monkeypatch, capsys):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(shutil, "which", lambda _tool: None)
    rc = cli.main(["engines", "install", "ollama", "--auto-install"])
    assert rc == 3
    plan = json.loads(capsys.readouterr().out)
    assert plan["missing_tools"] == ["brew"]


def test_engines_install_cli_runs_spec(monkeypatch, capsys):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(shutil, "which", lambda tool: f"/opt/homebrew/bin/{tool}")
    record, ran = run_ok(())
    monkeypatch.setattr(recommend, "_default_runner", record)
    rc = cli.main(
        ["engines", "install", "ollama", "--auto-install", "--no-reprofile"])
    assert rc == 0
    assert ran == [["brew", "install", "ollama"]]


def test_engines_install_auto_pick_uses_winget_on_windows(monkeypatch, capsys):
    """`splice engines install --auto` on Windows picks llamacpp via its
    per-OS Windows winget InstallSpec instead of failing platform_blocked."""
    win = host(os="windows", machine="AMD64", cpu="Ryzen",
               accels=(gpu("nvidia", "NVIDIA GeForce RTX 4090"),))
    monkeypatch.setattr(cli, "probe_host", lambda: win)
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(shutil, "which", lambda tool: r"C:\Windows\System32\winget.exe" if tool == "winget" else None)
    record, ran = run_ok(())
    monkeypatch.setattr(recommend, "_default_runner", record)
    rc = cli.main(["engines", "install", "--auto", "--no-reprofile"])
    assert rc == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["engine"] == "llamacpp"
    assert plan["kind"] == "winget"
    assert plan["platforms"] == ["windows"]
    assert "platform_blocked" not in plan
    assert ran == [["winget", "install", "--id", "ggml.llamacpp", "-e"]]


def test_engines_install_cli_command_failure_is_a_clean_error(
        monkeypatch, capsys):
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    monkeypatch.setattr(shutil, "which", lambda tool: f"/opt/homebrew/bin/{tool}")

    def boom(argv, _timeout):
        raise RuntimeError(f"{' '.join(argv)} exited 1: No formulae found")

    monkeypatch.setattr(recommend, "_default_runner", boom)
    rc = cli.main(
        ["engines", "install", "ollama", "--auto-install", "--no-reprofile"])
    assert rc == 5
    captured = capsys.readouterr()
    assert "No formulae found" in captured.err
    assert json.loads(captured.out)["engine"] == "ollama"


# ------------------------------------------------- catalog invariants -------

def test_every_automated_spec_declares_platforms():
    for family, info in recommend.ENGINE_CATALOG.items():
        spec = info.install
        if spec is None or spec.kind == "manual":
            continue
        assert spec.platforms, f"{family}: automated spec must name covered OSes"
        assert all(p in ("linux", "darwin", "windows") for p in spec.platforms)


def test_blocked_specs_carry_manual_steps():
    """A spec that can hit the platform gate must print a real next step,
    not just a repo slug."""
    for family, info in recommend.ENGINE_CATALOG.items():
        spec = info.install
        if spec is None or spec.platforms is None:
            continue
        assert spec.manual_steps, f"{family}: platform-blocked host needs manual steps"


def test_min_mem_floors_have_evidence():
    for cls_rows in recommend._MATRIX.values():
        for row in cls_rows.values():
            for r in row:
                if r.min_mem_gb is not None:
                    # floors exist only where the catalog note cites the size
                    info = recommend.ENGINE_CATALOG[r.family]
                    assert "GB" in info.note or "GB" in r.reason, r.family
