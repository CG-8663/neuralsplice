"""Forward-compatibility of the LSP1 header under C11 and C23 (Workbook #244).

`layer-splice/native/lsp1.c` is the one implementation of the frozen ABI v1
mailbox, and the Makefile pins `-std=c11` as the portable floor. The header now
also carries C23-only spellings — a bare `[[nodiscard]]` and single-argument
`static_assert` — behind `__STDC_VERSION__ >= 202311L` guards so a future
toolchain reads the modern attributes while today's C11 build stays green.

These tests compile the header rather than inspect it, because the failure this
guards against is a macro that expands to something a compiler rejects: an
unguarded `static_assert(x)` is a hard error under C11, and a mis-detected C23
(GCC <= 13 spells the mode `-std=c2x` and reports 202000) would take that branch
on a compiler that cannot parse it.
"""

import shutil
import subprocess
import textwrap
from pathlib import Path

import pytest

NATIVE = Path(__file__).resolve().parents[2] / "native"
HEADER = NATIVE / "lsp1.h"
SOURCE = NATIVE / "lsp1.c"

pytestmark = pytest.mark.skipif(
    shutil.which("cc") is None or not HEADER.exists(),
    reason="needs a C compiler and layer-splice/native/lsp1.h",
)


def _cc(*args, stdin=None):
    return subprocess.run(["cc", *args], input=stdin, capture_output=True, text=True)


def _accepts_std(std):
    """True when this compiler knows -std=<std> at all."""
    return _cc(f"-std={std}", "-fsyntax-only", "-x", "c", "/dev/null").returncode == 0


def _compile(source, std, *, warnings_as_errors=True):
    flags = [f"-std={std}", "-O0", "-Wall", "-Wextra", f"-I{NATIVE}", "-c", "-o", "/dev/null", "-x", "c", "-"]
    if warnings_as_errors:
        flags.insert(1, "-Werror")
    return _cc(*flags, stdin=source)


C11_STDS = [s for s in ("c11", "c17") if _accepts_std(s)]
C23_STDS = [s for s in ("c23", "c2x") if _accepts_std(s)]


def _is_real_c23(std):
    """True when -std=<std> actually reports a C23 __STDC_VERSION__ in the header.

    Only a genuine C23 compiler (202311L) takes the header's [[nodiscard]] and
    single-argument static_assert branch; GCC <= 13's `-std=c2x` reports 202000
    and stays on the C11 path.
    """
    probe = textwrap.dedent("""
        #include "lsp1.h"
        #if LSP1_C23
        LSP1_C23_IS_ONE
        #endif
        int main(void) { return 0; }
    """)
    result = _cc(f"-std={std}", "-I", str(NATIVE), "-E", "-x", "c", "-", stdin=probe)
    return "LSP1_C23_IS_ONE" in result.stdout


def test_the_repository_pin_is_still_the_c11_floor():
    """The Makefile's default standard is the portable floor this header targets."""
    makefile = (NATIVE / "Makefile").read_text()
    assert "-std=c11" in makefile, "lane-splice/native/Makefile no longer pins -std=c11"


def test_the_translation_unit_compiles_at_every_accepted_c11_standard():
    assert C11_STDS, "no C11-capable compiler"
    for std in C11_STDS:
        result = _compile(SOURCE.read_text(), std)
        assert result.returncode == 0, f"lsp1.c failed under -std={std}:\n{result.stderr}"


@pytest.mark.skipif(not C23_STDS, reason="compiler accepts neither -std=c23 nor -std=c2x")
def test_the_translation_unit_compiles_forward_at_c23():
    """A C23-mode build must not regress behind the C11 floor."""
    for std in C23_STDS:
        result = _compile(SOURCE.read_text(), std)
        assert result.returncode == 0, f"lsp1.c failed under -std={std}:\n{result.stderr}"


def test_the_c23_guard_does_not_claim_c23_below_202311l():
    """GCC <= 13's -std=c2x reports 202000; the guard must stay on the C11 path there."""
    source = textwrap.dedent("""
        #include "lsp1.h"
        #ifdef __STDC_VERSION__
        #if __STDC_VERSION__ < 202311L && LSP1_C23 != 0
        #error "LSP1_C23 claimed C23 on a pre-C23 __STDC_VERSION__"
        #endif
        #endif
        int main(void) { return 0; }
    """)
    for std in C11_STDS:
        result = _compile(source, std)
        assert result.returncode == 0, f"guard mis-detected C23 under -std={std}:\n{result.stderr}"


def test_single_argument_static_assert_is_behind_the_c23_guard():
    """LSP1_STATIC_ASSERT must be the one-argument spelling only under real C23."""
    source = textwrap.dedent("""
        #include "lsp1.h"
        LSP1_STATIC_ASSERT(sizeof(int) >= 2);
        int main(void) { return 0; }
    """)
    for std in [*C11_STDS, *C23_STDS]:
        result = _compile(source, std)
        assert result.returncode == 0, f"LSP1_STATIC_ASSERT failed under -std={std}:\n{result.stderr}"


def test_a_failing_static_assert_still_fails_the_build():
    """The assert must be real, not a macro that swallows its condition."""
    source = textwrap.dedent("""
        #include "lsp1.h"
        LSP1_STATIC_ASSERT(sizeof(int) == 0);
        int main(void) { return 0; }
    """)
    for std in [*C11_STDS, *C23_STDS]:
        result = _compile(source, std, warnings_as_errors=False)
        assert result.returncode != 0, f"a false ABI assert compiled under -std={std}"


def test_nodiscard_flags_a_dropped_channel_capacity():
    """The attribute must warn where it matters: a dropped query result."""
    source = textwrap.dedent("""
        #include "lsp1.h"
        int main(void) { lsp1_channel_dtype(0); return 0; }
    """)
    for std in [*C11_STDS, *C23_STDS]:
        result = _compile(source, std, warnings_as_errors=False)
        combined = result.stdout + result.stderr
        assert "ignored" in combined or "unused" in combined, (
            f"dropping lsp1_channel_dtype's result raised no diagnostic under -std={std}: {combined}")


def test_a_binding_silences_nodiscard():
    """A call site that means to drop a result binds it, then casts the binding.

    This is the portable suppression: [[nodiscard]] is silenced by a `(void)`
    cast, but GCC/Clang's __attribute__((warn_unused_result)) fallback is not —
    an assignment is what satisfies both spellings (documented on LSP1_NODISCARD).
    """
    source = textwrap.dedent("""
        #include "lsp1.h"
        int main(void) { uint32_t d = lsp1_channel_dtype(0); (void)d; return 0; }
    """)
    for std in [*C11_STDS, *C23_STDS]:
        result = _compile(source, std)
        assert result.returncode == 0, f"binding did not silence LSP1_NODISCARD under -std={std}:\n{result.stderr}"


def test_the_fallback_attribute_is_not_silenced_by_a_void_cast():
    """Pin the documented divergence so a later `[[nodiscard]]`-only change is deliberate.

    Under a real C23 compiler the standard attribute *is* silenced by a `(void)`
    cast; where the header falls back to the GNU attribute it is not. Asserting
    the current behaviour keeps the distinction visible instead of letting a
    reader assume the two spellings are interchangeable.
    """
    source = textwrap.dedent("""
        #include "lsp1.h"
        int main(void) { (void)lsp1_channel_dtype(0); return 0; }
    """)
    gnu_fallback = [s for s in [*C11_STDS, *C23_STDS] if not _is_real_c23(s)]
    if not gnu_fallback:
        pytest.skip("every accepted standard reaches the real C23 [[nodiscard]] branch")
    for std in gnu_fallback:
        result = _cc(f"-std={std}", "-O0", "-Wall", "-Wextra", f"-I{NATIVE}",
                     "-c", "-o", "/dev/null", "-x", "c", "-", stdin=source)
        combined = result.stdout + result.stderr
        assert "ignoring return value" in combined, (
            "the GNU fallback unexpectedly accepted a bare (void) cast; if the header "
            f"now always uses [[nodiscard]], update this test. Output: {combined}")


def test_the_header_is_still_valid_cpp():
    """The header is @cImport'ed and #included from C++ workers."""
    if shutil.which("c++") is None:
        pytest.skip("no C++ compiler")
    source = textwrap.dedent("""
        #include "lsp1.h"
        int main() { (void)lsp1_channel_capacity(nullptr); return 0; }
    """)
    result = subprocess.run(
        ["c++", "-std=c++17", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE}", "-c", "-o", "/dev/null", "-x", "c++", "-"],
        input=source, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_the_abi_offsets_are_asserted_in_the_source():
    """The asserts are the guard; their absence would let a layout change ship silently."""
    source = SOURCE.read_text()
    assert "LSP1_STATIC_ASSERT(OFF_MAGIC == 0)" in source
    assert "LSP1_STATIC_ASSERT(OFF_WSEQ == 64)" in source
    assert "LSP1_STATIC_ASSERT(OFF_RSEQ == 128)" in source
    assert "LSP1_STATIC_ASSERT(LSP1_HEADER_SIZE == 4096u)" in source
