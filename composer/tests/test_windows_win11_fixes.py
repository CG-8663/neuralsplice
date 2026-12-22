"""Focused unit tests for native Windows 11 fixes:
1. Per-OS InstallSpec (llamacpp Windows winget + missing-tool hint)
2. HTTP-only endpoint vs spawnable managed LSP1 worker distinction in
   `splice engines recommend` and `splice up <model.gguf>`
3. Non-elevated Windows 11 HKCU Run autostart + MINUTE LIMITED watchdog
"""

from __future__ import annotations

import io
import json
import platform
import subprocess
from pathlib import Path
from unittest.mock import Mock

from hccomposer import cli, discovery, recommend, service
from hccomposer.hardware import Accelerator, HostInventory

NOW = "2026-12-21T00:00:00+00:00"


def _win_5090() -> HostInventory:
    return HostInventory(
        hostname="win11-5090",
        os="windows",
        os_release="11",
        machine="AMD64",
        cpu_model="AMD Ryzen 9",
        cpu_count=16,
        ram_bytes=64 << 30,
        accelerators=(
            Accelerator(
                kind="gpu",
                vendor="nvidia",
                name="NVIDIA GeForce RTX 5090",
                driver="572.16",
                dedicated_memory_bytes=32 << 30,
            ),
        ),
        notes=(),
        probed_at=NOW,
    )


def test_llamacpp_windows_install_spec_uses_winget_and_not_platform_blocked():
    win_plan = recommend.plan_install("llamacpp", system="windows")
    assert win_plan is not None
    assert win_plan["kind"] == "winget"
    assert win_plan["commands"] == [["winget", "install", "--id", "ggml.llamacpp", "-e"]]
    assert win_plan["platforms"] == ["windows"]
    assert "llama-server.exe" in win_plan["launch"]

    # Linux/macOS still resolve the Homebrew spec.
    linux_plan = recommend.plan_install("llamacpp", system="linux")
    assert linux_plan is not None
    assert linux_plan["kind"] == "brew"
    assert linux_plan["commands"] == [["brew", "install", "llama.cpp"]]

    # Missing winget returns rc=3 with actionable hint (never platform_blocked rc=2).
    err = io.StringIO()
    plan, rc = recommend.run_install(
        "llamacpp",
        auto=True,
        dry_run=False,
        system="windows",
        which=lambda _tool: None,
        err=err,
    )
    assert rc == 3
    assert plan is not None and plan["missing_tools"] == ["winget"]
    assert "platform_blocked" not in plan
    assert "ggml-org/llama.cpp/releases" in err.getvalue()


def test_engine_mode_summary_distinguishes_http_only_from_managed_worker(tmp_path):
    # HTTP llama-server running without ls-worker-llamacpp.exe -> http_only_endpoints flags it.
    summary_http_only = recommend.engine_mode_summary(
        ["llamacpp"],
        system="windows",
        env={},
        which=lambda _tool: None,
        native_dir=tmp_path,
    )
    assert summary_http_only["http_endpoints"] == ["llamacpp"]
    assert summary_http_only["managed_workers"] == []
    assert summary_http_only["http_only_endpoints"] == ["llamacpp"]
    assert summary_http_only["mode_note"] is not None
    assert "http-proxy" in summary_http_only["mode_note"]
    assert "ls-worker-llamacpp.exe" in summary_http_only["mode_note"]

    # Once ls-worker-llamacpp.exe exists in native_dir, managed worker is recognized.
    worker = tmp_path / "ls-worker-llamacpp.exe"
    worker.write_bytes(b"MZ")
    summary_managed = recommend.engine_mode_summary(
        ["llamacpp"],
        system="windows",
        env={},
        which=lambda _tool: None,
        native_dir=tmp_path,
    )
    assert summary_managed["managed_workers"] == ["llamacpp"]
    assert summary_managed["managed_worker_paths"]["llamacpp"] == str(worker)
    assert summary_managed["http_only_endpoints"] == []
    assert summary_managed["mode_note"] is None


def test_engines_recommend_cli_reports_http_vs_managed_split(tmp_path, monkeypatch, capsys):
    win = _win_5090()
    snap = discovery.TopologySnapshot(
        probed_at=NOW,
        host=win,
        engines=(
            discovery.DiscoveredEngine(
                url="http://127.0.0.1:8080",
                family="llamacpp",
                models=("Qwen3-30B-Q4_K_M.gguf",),
                healthy=True,
                latency_s=0.01,
                probed_at=NOW,
            ),
        ),
        links=(),
    )
    state = tmp_path / "topology.json"
    discovery.TopologyStore(state).save(snap)

    monkeypatch.setattr(cli, "probe_host", lambda: win)
    monkeypatch.setattr(recommend, "find_managed_worker", lambda *a, **k: None)

    rc = cli.main(["engines", "recommend", "--state", str(state)])
    assert rc == 0
    captured = capsys.readouterr()
    out = json.loads(captured.out)
    assert out["http_endpoints"] == ["llamacpp"]
    assert out["managed_workers"] == []
    assert out["http_only_endpoints"] == ["llamacpp"]
    assert "ls-worker-llamacpp.exe" in out["mode_note"]
    assert "http-proxy" in captured.err


def test_up_model_prints_proxy_vs_managed_guidance_when_http_live_without_worker(
    tmp_path, monkeypatch, capsys
):
    model = tmp_path / "qwen3.gguf"
    model.write_bytes(b"GGUF" + b"\x00" * 32)

    monkeypatch.setattr(cli.sys, "platform", "win32")
    monkeypatch.setattr(platform, "system", lambda: "Windows")
    monkeypatch.setattr(cli.shutil, "which", lambda name: "splice-door.exe" if name == "splice-door" else None)
    monkeypatch.setattr(recommend, "find_managed_worker", lambda *a, **k: None)
    monkeypatch.setattr(cli, "_live_http_llamacpp_url", lambda *a, **k: "http://127.0.0.1:8080")
    monkeypatch.setattr(cli, "_native_dflash2_running", lambda _w: None)

    run_mock = Mock()
    run_mock.return_value.returncode = 1
    monkeypatch.setattr(cli.subprocess, "run", run_mock)

    rc = cli.main(["up", str(model), "--no-auto-draft"])
    assert rc == 1
    err = capsys.readouterr().err
    assert "http://127.0.0.1:8080" in err
    assert "ls-worker-llamacpp.exe" in err
    assert "bare `splice up`" in err
    assert "build-worker-llamacpp.ps1" in err


def test_windows_schtasks_commands_uses_hkcu_run_without_onlogon(tmp_path):
    cmds = service.windows_schtasks_commands(tmp_path / "home")
    joined = [" ".join(c) for c in cmds]
    assert any(c[:3] == ["reg", "add", service.WINDOWS_RUN_REG_KEY] for c in cmds)
    assert any("/SC MINUTE /MO 1 /RL LIMITED" in s for s in joined)
    assert not any("ONLOGON" in s for s in joined)
    assert not any("HIGHEST" in s for s in joined)


def test_windows_watchdog_tr_fits_schtasks_261_limit_for_long_user_names(tmp_path):
    """schtasks /Create rejects a /TR over 261 characters. The watchdog action
    must stay under the limit for the longest plausible profile path, so the
    healthcheck resolves its launcher through $PSScriptRoot instead of taking
    the full launcher path as an argument."""
    from pathlib import PureWindowsPath

    for name in ("bo", "joshua", "Administrator", "A_very_long_domain_user_name_32"):
        home = PureWindowsPath("C:/Users") / name
        cmds = service.windows_schtasks_commands(home)
        tr = next(c[-1] for c in cmds if c[:2] == ["schtasks", "/Create"] and "/TR" in c)
        assert len(tr) <= 261, f"{name}: /TR is {len(tr)} chars"
        assert "-Launcher" not in tr
        assert "-File" in tr
        assert "-BaseUrl" in tr


def test_windows_install_drops_legacy_frontdoor_task_best_effort(tmp_path):
    """Elevated installs left an ONLOGON task named NeuralSpliceFrontdoor; a
    missing delete must not fail the install and must not leave a second door
    starting at logon."""
    deploy = service.deploy_dir()
    assert deploy is not None
    calls: list[list[str]] = []

    def boom(argv):
        calls.append(argv)
        raise subprocess.CalledProcessError(1, argv)

    report = service.install(deploy, system="Windows", home=tmp_path / "home", run=boom)
    assert calls[0] == ["schtasks", "/Delete", "/TN", service.WINDOWS_FRONTDOOR_TASK, "/F"]
    # best-effort: the failed legacy delete is not an install error; only the
    # three registration/start failures are (the real deploy dir has a valid
    # healthcheck.ps1, so placement succeeds).
    assert len(report["errors"]) == 3


def test_windows_uninstall_stops_running_door_and_legacy_task(tmp_path):
    """Uninstall kills whatever listens on the door port (the running door),
    drops the legacy ONLOGON task, then removes registrations and scripts."""
    calls: list[list[str]] = []
    report = service.uninstall(
        system="Windows", home=tmp_path / "home", port=18093,
        run=lambda argv: calls.append(argv) or "")
    assert not report["errors"]
    stop_cmd = calls[0]
    assert stop_cmd[:4] == ["powershell.exe", "-NoProfile", "-NonInteractive", "-Command"]
    assert "Get-NetTCPConnection -LocalPort 18093 -State Listen" in stop_cmd[4]
    assert calls[1] == ["schtasks", "/Delete", "/TN", service.WINDOWS_FRONTDOOR_TASK, "/F"]


def test_windows_smoke_registers_the_real_watchdog_command_shape():
    """splice-windows-smoke.ps1 must exercise the production /TR shape — an
    inert short action passes while the real command overflows 261 chars."""
    smoke = (Path(__file__).resolve().parents[2]
             / "packaging" / "windows" / "splice-windows-smoke.ps1")
    text = smoke.read_text(encoding="utf-8")
    assert "-ExecutionPolicy Bypass -File" in text
    assert "splice-healthcheck.ps1" in text
    assert "-BaseUrl" in text
    assert "watchdogAction.Length -gt 261" in text
    # and the package allowlist accepts the worker's runtime DLLs only
    assert 'EndsWith(".dll")' in text
    assert "ls-worker-llamacpp.exe" in text
