import subprocess
import sys


def test_windows_can_import_layersplice_without_posix_mailbox(monkeypatch):
    monkeypatch.delenv("LSP1_SHM_DIR", raising=False)
    subprocess.run([sys.executable, "-c", """
import ctypes, errno, os, platform, sys, tempfile
from unittest.mock import patch

sys.platform = 'win32'
if hasattr(os, 'uname'):
    del os.uname
with patch.object(ctypes, 'CDLL', side_effect=AssertionError('POSIX libc loaded')):
    from layersplice import mailbox
assert mailbox._SHM_DIR == tempfile.gettempdir()
assert mailbox._ATOM is None
try:
    mailbox._futex(0, mailbox.FUTEX_WAKE, 1)
except OSError as exc:
    assert exc.errno == errno.ENOSYS
else:
    raise AssertionError('Windows cannot use Linux futexes')
"""], check=True)
