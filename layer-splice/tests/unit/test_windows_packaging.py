"""Structural checks for the Windows release packaging scripts.

packaging/windows/package-release.ps1 stages the five PE32+ executables
that `zig build windows` emits (win_bins in
native/splice-core/build.zig) plus a sha256sum-compatible SHA256SUMS;
packaging/windows/splice-windows-smoke.ps1 verifies the payload on the
target machine and exercises unprivileged schtasks registration. These
tests pin the contract both scripts share with build.zig so the list
cannot drift, and keep the smoke script elevation-free.
"""

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
PACKAGING = REPO / "packaging" / "windows"
PACKAGE_PS1 = PACKAGING / "package-release.ps1"
SMOKE_PS1 = PACKAGING / "splice-windows-smoke.ps1"
BUILD_ZIG = REPO / "layer-splice" / "native" / "splice-core" / "build.zig"


def _win_bins():
    text = BUILD_ZIG.read_text(encoding="utf-8")
    block = re.search(r"win_bins\s*=\s*\[_\]struct.*?\{(.*?)\n    \};", text, re.S)
    assert block, "win_bins table not found in build.zig"
    return re.findall(r'\.name\s*=\s*"([^"]+)"', block.group(1))


def _required_exes(ps1: Path):
    text = ps1.read_text(encoding="utf-8")
    block = re.search(r"\$RequiredExes\s*=\s*@\((.*?)\)", text, re.S)
    assert block, f"$RequiredExes not found in {ps1.name}"
    return re.findall(r'"([^"]+\.exe)"', block.group(1))


def test_scripts_exist():
    assert PACKAGE_PS1.is_file()
    assert SMOKE_PS1.is_file()


def test_required_exes_match_build_zig_win_bins():
    expected = sorted(name + ".exe" for name in _win_bins())
    assert sorted(_required_exes(PACKAGE_PS1)) == expected
    assert sorted(_required_exes(SMOKE_PS1)) == expected


def test_package_script_writes_sha256sums_and_verifies():
    text = PACKAGE_PS1.read_text(encoding="utf-8")
    assert "SHA256SUMS" in text
    assert "Get-FileHash" in text and "-Algorithm SHA256" in text
    # sha256sum -c compatible: '<hash> *<name>' binary marker.
    assert '"$hash *$name"' in text
    # The staged payload must pass its own Assert-Payload before exit.
    assert "Assert-Payload -Dir $OutDir" in text
    # PE32+ gate: MZ header check on every required exe.
    assert "0x4D" in text and "0x5A" in text


def test_smoke_script_verifies_manifest_and_executables():
    text = SMOKE_PS1.read_text(encoding="utf-8")
    assert "SHA256SUMS" in text
    assert "Get-FileHash" in text and "-Algorithm SHA256" in text
    assert "0x4D" in text and "0x5A" in text
    # Fails the run on any mismatch rather than warn-and-pass.
    assert "exit 1" in text and "exit 0" in text


def test_smoke_script_registers_hkcu_run_and_limited_watchdog_and_cleans_up():
    text = SMOKE_PS1.read_text(encoding="utf-8")
    # Matches hccomposer.service.windows_schtasks_commands: HKCU Run for
    # non-elevated Windows 11 logon autostart (never /SC ONLOGON, which fails
    # Access is denied without UAC elevation) + /SC MINUTE /MO 1 /RL LIMITED.
    assert r"HKCU:\Software\Microsoft\Windows\CurrentVersion\Run" in text
    assert "Set-ItemProperty" in text
    assert "Get-ItemProperty" in text
    assert "Remove-ItemProperty" in text
    assert "/SC ONLOGON" not in text
    assert "/SC MINUTE" in text and "/MO 1" in text
    assert "/RL LIMITED" in text
    assert "HIGHEST" not in text
    assert "schtasks.exe /Create" in text
    assert "schtasks.exe /Query" in text
    # The smoke registers the REAL production /TR shape — an inert short
    # action would pass while the real command overflows schtasks'
    # 261-character /TR limit.
    assert "splice-healthcheck.ps1" in text and "-ExecutionPolicy Bypass -File" in text
    assert "watchdogAction.Length -gt 261" in text
    # finally-block cleanup unless -KeepTasks; per-run suffix avoids
    # colliding with a real installation's task/value names.
    assert "schtasks.exe /Delete" in text and "schtasks.exe /End" in text
    assert "KeepTasks" in text
    assert "NewGuid" in text


def test_scripts_have_balanced_powershell_blocks():
    for ps1 in (PACKAGE_PS1, SMOKE_PS1):
        text = ps1.read_text(encoding="utf-8")
        # Strip comments and here-strings are absent by construction;
        # a crude brace/paren balance catches truncated edits.
        code = re.sub(r"<#.*?#>", "", text, flags=re.S)
        code = re.sub(r"#.*", "", code)
        code = re.sub(r"'[^']*'", "''", code)
        code = re.sub(r'"(?:[^"`]|`.)*"', '""', code)
        for open_ch, close_ch in (("{", "}"), ("(", ")"), ("[", "]")):
            assert code.count(open_ch) == code.count(close_ch), (
                f"{ps1.name}: unbalanced {open_ch}{close_ch}"
            )


def test_no_machine_specific_paths_or_elevation():
    for ps1 in (PACKAGE_PS1, SMOKE_PS1):
        text = ps1.read_text(encoding="utf-8")
        assert "omp-studio" not in text
        assert "joshuawarren" not in text
        assert "sudo" not in text
        assert "RunAs" not in text


def _top_param_block(ps1: Path) -> str:
    text = ps1.read_text(encoding="utf-8")
    m = re.search(r"\[CmdletBinding\(\)\]\s*param\(", text)
    assert m, f"top-level [CmdletBinding()] param(...) not found in {ps1.name}"
    start = m.end() - 1
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return text[m.start() : idx + 1]
    raise AssertionError(f"unterminated param(...) block in {ps1.name}")


def test_param_block_does_not_invoke_join_path_psscriptroot():
    for ps1 in (PACKAGE_PS1, SMOKE_PS1):
        param_block = _top_param_block(ps1)
        assert "Join-Path" not in param_block, (
            f"{ps1.name}: param() must not call Join-Path (breaks PowerShell 5.1 -File)"
        )
        assert "$PSScriptRoot" not in param_block, (
            f"{ps1.name}: param() must not evaluate $PSScriptRoot (empty in PS 5.1 -File)"
        )
    pkg_body = PACKAGE_PS1.read_text(encoding="utf-8").split(_top_param_block(PACKAGE_PS1), 1)[1]
    assert "$ZigOut = Join-Path $PSScriptRoot" in pkg_body
    assert "$OutDir = Join-Path $PSScriptRoot" in pkg_body
    smoke_body = SMOKE_PS1.read_text(encoding="utf-8").split(_top_param_block(SMOKE_PS1), 1)[1]
    assert "$PackageDir = $PSScriptRoot" in smoke_body


def test_both_scripts_enforce_fixed_payload_allowlist_and_manifest_hygiene():
    for ps1 in (PACKAGE_PS1, SMOKE_PS1):
        text = ps1.read_text(encoding="utf-8")
        assert '"splice-windows-smoke.ps1"' in text
        assert '"ls-worker-llamacpp.exe"' in text
        assert "$RequiredScripts" in text
        assert "$BundledExes" in text
        assert '"splice.exe"' in text and '"ls-worker-llamacpp.exe"' in text
        assert "$AllowedPayload = @($RequiredExes + $BundledExes + $RequiredScripts)" in text
        # Reject malformed, disallowed (e.g. path traversal), and duplicate entries.
        assert "-notmatch '^([0-9a-fA-F]{64}) [ *](\\S+)\\s*$'" in text
        assert "$AllowedPayload -notcontains $name" in text
        assert "duplicate SHA256SUMS entry" in text
        # Allowlist check must precede Join-Path inside manifest verification.
        allow_pos = text.index("$AllowedPayload -notcontains $name")
        verify_loop_pos = text.index("foreach ($name in $AllowedPayload)")
        assert allow_pos < verify_loop_pos, (
            f"{ps1.name}: allowlist rejection must occur before joining payload paths"
        )
    pkg_text = PACKAGE_PS1.read_text(encoding="utf-8")
    assert 'throw "missing required packaging script: $src"' in pkg_text
    assert "Compress-Archive" in pkg_text
    assert "WorkerBin" in pkg_text
    assert "splice-core.exe" in pkg_text
    # splice.exe is a copy of the zig splice-core binary, not a sixth win_bin.
    assert '"splice.exe"' in pkg_text and '"ls-worker-llamacpp.exe"' in pkg_text
    assert "[string]$WorkerBin" in pkg_text


def test_release_bundle_verifier_checks_sums_and_contents():
    import hashlib
    import io
    import sys
    import tempfile
    import zipfile

    sys.path.insert(0, str(REPO / "packaging" / "windows"))
    from verify_bundle import BundleError, verify_windows_bundle

    names = (
        "splice.exe",
        "ls-worker-llamacpp.exe",
        "splice-core.exe",
        "splice-engine-door.exe",
        "splice-heat-replay.exe",
        "splm-dump.exe",
        "tier2-shm-tool.exe",
        "splice-windows-smoke.ps1",
    )
    files = {name: b"MZ" + name.encode() for name in names if name.endswith(".exe")}
    files["splice-windows-smoke.ps1"] = b"Write-Host ok\n"
    lines = [f"{hashlib.sha256(files[name]).hexdigest()} *{name}" for name in names]
    files["SHA256SUMS"] = ("\n".join(lines) + "\n").encode()

    def zipped(payload):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for name, body in payload.items():
                zf.writestr(name, body)
        return buf.getvalue()

    with tempfile.TemporaryDirectory() as td:
        good = Path(td) / "bundle.zip"
        good.write_bytes(zipped(files))
        verify_windows_bundle(good)
        bad = dict(files)
        bad["splice.exe"] = b"MZ-tampered"
        tampered = Path(td) / "tampered.zip"
        tampered.write_bytes(zipped(bad))
        try:
            verify_windows_bundle(tampered)
        except BundleError as exc:
            assert "SHA256SUMS" in str(exc)
        else:
            raise AssertionError("tampered zip was accepted")


def test_windows_zip_workflow_bundles_worker_beside_splice_exe():
    wf = REPO / ".github" / "workflows" / "windows-zip.yml"
    assert wf.is_file(), "Windows zip workflow missing"
    text = wf.read_text(encoding="utf-8")
    assert "splice.exe" in text
    assert "ls-worker-llamacpp.exe" in text
    assert "neuralsplice-windows-x86_64.zip" in text
    assert "actions/upload-artifact@" in text
    assert "package-release.ps1" in text
    # The worker is a local build product. Do not fetch llama.cpp or weights here.
    assert "git clone" not in text
    assert "gguf" not in text.lower()


def test_windows_worker_build_files_exist_and_stay_balanced():
    build_ps1 = PACKAGING / "build-worker-llamacpp.ps1"
    cmake_file = REPO / "layer-splice" / "native" / "CMakeLists.txt"
    assert build_ps1.is_file()
    assert cmake_file.is_file()
    ps_text = build_ps1.read_text(encoding="utf-8")
    assert "ls-worker-llamacpp.exe" in ps_text
    assert "DLLAMA_SRC=" in ps_text and "DLLAMA_BUILD=" in ps_text
    cm_text = cmake_file.read_text(encoding="utf-8")
    assert "add_executable(ls-worker-llamacpp ls_worker_llamacpp.cpp)" in cm_text
    assert "WIN32_LEAN_AND_MEAN" in cm_text and "NOMINMAX" in cm_text


def test_smoke_script_tracks_created_tasks_and_fails_on_delete_error():
    text = SMOKE_PS1.read_text(encoding="utf-8")
    assert "$createdRegValue" in text
    assert "$createdTasks" in text
    assert "$createdTasks.Add($watchdogTask)" in text
    assert "foreach ($task in $createdTasks)" in text
    assert "schtasks.exe /Delete /TN $task /F" in text
    assert "if ($delRc -ne 0)" in text
    assert 'Add-Failure "schtasks /Delete $task exited' in text
    assert 'Add-Failure "HKCU Run cleanup for $frontdoorRegValue threw:' in text


def test_ps1_scripts_use_valid_split_path_and_ps51_safe_probe():
    """Split-Path -LiteralPath cannot be combined with -Parent in PowerShell,
    and PowerShell 5.1 terminates on native stderr under ErrorActionPreference=Stop."""
    for ps1 in PACKAGING.glob("*.ps1"):
        text = ps1.read_text(encoding="utf-8")
        assert not re.search(r"Split-Path\b[^\n]*-LiteralPath\b[^\n]*-Parent\b", text), (
            f"{ps1.name}: invalid parameter set Split-Path -LiteralPath ... -Parent"
        )
        assert not re.search(r"Split-Path\b[^\n]*-Parent\b[^\n]*-LiteralPath\b", text), (
            f"{ps1.name}: invalid parameter set Split-Path -Parent ... -LiteralPath"
        )
    build_text = (PACKAGING / "build-worker-llamacpp.ps1").read_text(encoding="utf-8")
    assert '$ErrorActionPreference = "Continue"' in build_text
    assert '$ErrorActionPreference = $prevErrorAction' in build_text
