"""Unit tests for Windows executable resolution in layersplice.adapters."""

from layersplice import adapters


def test_resolve_bin_prefers_exe_in_native_dir_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(adapters, "NATIVE", str(tmp_path))
    monkeypatch.setattr(adapters.sys, "platform", "win32")
    monkeypatch.setattr(adapters.shutil, "which", lambda _name: None)

    exe = tmp_path / "ls-worker-llamacpp.exe"
    exe.write_bytes(b"MZ")
    assert adapters._resolve_bin("ls-worker-llamacpp") == str(exe)


def test_resolve_bin_falls_back_to_bare_name_in_native_dir_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(adapters, "NATIVE", str(tmp_path))
    monkeypatch.setattr(adapters.sys, "platform", "win32")
    monkeypatch.setattr(adapters.shutil, "which", lambda _name: None)

    bare = tmp_path / "ls-worker-llamacpp"
    bare.write_bytes(b"bin")
    assert adapters._resolve_bin("ls-worker-llamacpp") == str(bare)


def test_resolve_bin_finds_exe_on_path_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(adapters, "NATIVE", str(tmp_path))
    monkeypatch.setattr(adapters.sys, "platform", "win32")
    monkeypatch.setattr(
        adapters.shutil,
        "which",
        lambda name: r"C:\tools\ls-worker-llamacpp.exe" if name == "ls-worker-llamacpp.exe" else None,
    )

    assert adapters._resolve_bin("ls-worker-llamacpp") == r"C:\tools\ls-worker-llamacpp.exe"


def test_resolve_bin_checks_abs_path_with_exe_on_windows(tmp_path, monkeypatch):
    monkeypatch.setattr(adapters.sys, "platform", "win32")
    exe = tmp_path / "custom-worker.exe"
    exe.write_bytes(b"MZ")
    assert adapters._resolve_bin(str(tmp_path / "custom-worker")) == str(exe)
    assert adapters._resolve_bin(str(exe)) == str(exe)


def test_resolve_bin_ignores_exe_on_posix(tmp_path, monkeypatch):
    monkeypatch.setattr(adapters, "NATIVE", str(tmp_path))
    monkeypatch.setattr(adapters.sys, "platform", "linux")
    monkeypatch.setattr(adapters.os, "name", "posix")

    (tmp_path / "ls-worker-llamacpp.exe").write_bytes(b"MZ")
    assert adapters._resolve_bin("ls-worker-llamacpp") == "ls-worker-llamacpp"
