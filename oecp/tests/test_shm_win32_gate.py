"""oecp_shm.c stays a POSIX fabric and must not truncate a Win32 off_t cast."""

from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "c" / "oecp_shm.c"


def test_win32_compile_is_a_hard_error_and_size_is_checked_before_truncate():
    text = SRC.read_text(encoding="utf-8")
    assert "#if defined(_WIN32)" in text
    assert "#error" in text
    truncate_at = text.index("ftruncate(fd, (off_t)region_size)")
    check_at = text.index("(uint64_t)(off_t)region_size != region_size")
    assert check_at < truncate_at
