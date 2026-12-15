"""Drift tripwire for the http_limits duplication.

specfabric.http_limits is a byte-identical copy of hccomposer.http_limits —
the HTTP request-admission trust boundary (Content-Length / body-JSON /
messages / max_tokens) — and each package's suite only exercises its own copy,
so a one-sided edit would pass both suites while the two front doors silently
validated requests differently. This pin turns that divergence into a loud
failure: either port the change to the other copy, or delete/adjust this
tripwire consciously when the packages are meant to diverge (or better, dedupe
into one shared module)."""
from pathlib import Path

_LOCAL = Path(__file__).resolve().parents[1] / "src" / "specfabric" / "http_limits.py"
_COMPOSER = (Path(__file__).resolve().parents[2]
             / "composer" / "src" / "hccomposer" / "http_limits.py")


def test_the_two_http_limits_copies_are_byte_identical():
    assert _LOCAL.read_bytes() == _COMPOSER.read_bytes(), (
        f"{_LOCAL} and {_COMPOSER} diverged — port the change across (both "
        "front doors must admit requests identically) or drop this tripwire "
        "deliberately")
