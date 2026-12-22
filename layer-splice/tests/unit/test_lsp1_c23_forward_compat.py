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

# Collection must never run a compiler. Probing `-std=` at import time meant a
# missing `cc` (or a compiler that rejects the probe) raised during collection,
# which aborts the whole session with an error instead of skipping this module.
# The probes below are lazy: they run once, on first use, after pytest has
# already decided the module is being executed.
pytestmark = pytest.mark.skipif(
    shutil.which("cc") is None or not HEADER.exists(),
    reason="needs a C compiler and layer-splice/native/lsp1.h",
)

_ACCEPTS_STD: dict[str, bool] = {}


def _accepts_std_cached(std: str) -> bool:
    if std not in _ACCEPTS_STD:
        if shutil.which("cc") is None:
            _ACCEPTS_STD[std] = False
        else:
            _ACCEPTS_STD[std] = _accepts_std(std)
    return _ACCEPTS_STD[std]


_CC_BIN: list[str] = []


def _cc_bin() -> str:
    """The one compiler binary this suite probes AND compiles with, resolved once.

    These must be the same binary. A probe that inspected `gcc` while compilation
    used `cc` silently described the wrong compiler whenever the two differ — the
    case that bit this file was cc = Clang 14 next to gcc = GCC 12, where the
    GCC-only branch was selected by probing GCC and then "verified" by compiling
    with Clang. Resolving once, here, makes that divergence impossible.
    """
    if not _CC_BIN:
        _CC_BIN.append(shutil.which("cc") or "cc")
    return _CC_BIN[0]


def _cc(*args, stdin=None):
    return subprocess.run([_cc_bin(), *args], input=stdin, capture_output=True, text=True)


def _accepts_std(std):
    """True when this compiler knows -std=<std> at all."""
    return _cc(f"-std={std}", "-fsyntax-only", "-x", "c", "/dev/null").returncode == 0


def _compile(source, std, *, warnings_as_errors=True):
    flags = [f"-std={std}", "-O0", "-Wall", "-Wextra", f"-I{NATIVE}", "-c", "-o", "/dev/null", "-x", "c", "-"]
    if warnings_as_errors:
        flags.insert(1, "-Werror")
    return _cc(*flags, stdin=source)


def _stds(*candidates: str) -> list[str]:
    """The accepted standards, resolved lazily so collection runs no compiler."""
    return [s for s in candidates if _accepts_std_cached(s)]


C11_STDS = ("c11", "c17")
C23_STDS = ("c23", "c2x")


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
    stds = _stds(*C11_STDS)
    assert stds, "no C11-capable compiler"
    for std in stds:
        result = _compile(SOURCE.read_text(), std)
        assert result.returncode == 0, f"lsp1.c failed under -std={std}:\n{result.stderr}"


def test_the_translation_unit_compiles_forward_at_c23():
    """A C23-mode build must not regress behind the C11 floor."""
    stds = _stds(*C23_STDS)
    if not stds:
        pytest.skip("compiler accepts neither -std=c23 nor -std=c2x")
    for std in stds:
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
    for std in _stds(*C11_STDS):
        result = _compile(source, std)
        assert result.returncode == 0, f"guard mis-detected C23 under -std={std}:\n{result.stderr}"


def test_single_argument_static_assert_is_behind_the_c23_guard():
    """LSP1_STATIC_ASSERT must be the one-argument spelling only under real C23."""
    source = textwrap.dedent("""
        #include "lsp1.h"
        LSP1_STATIC_ASSERT(sizeof(int) >= 2);
        int main(void) { return 0; }
    """)
    for std in [*_stds(*C11_STDS), *_stds(*C23_STDS)]:
        result = _compile(source, std)
        assert result.returncode == 0, f"LSP1_STATIC_ASSERT failed under -std={std}:\n{result.stderr}"


def test_a_failing_static_assert_still_fails_the_build():
    """The assert must be real, not a macro that swallows its condition."""
    source = textwrap.dedent("""
        #include "lsp1.h"
        LSP1_STATIC_ASSERT(sizeof(int) == 0);
        int main(void) { return 0; }
    """)
    for std in [*_stds(*C11_STDS), *_stds(*C23_STDS)]:
        result = _compile(source, std, warnings_as_errors=False)
        assert result.returncode != 0, f"a false ABI assert compiled under -std={std}"


def test_nodiscard_flags_a_dropped_channel_capacity():
    """The attribute must warn where it matters: a dropped query result."""
    source = textwrap.dedent("""
        #include "lsp1.h"
        int main(void) { lsp1_channel_dtype(0); return 0; }
    """)
    for std in [*_stds(*C11_STDS), *_stds(*C23_STDS)]:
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
    for std in [*_stds(*C11_STDS), *_stds(*C23_STDS)]:
        result = _compile(source, std)
        assert result.returncode == 0, f"binding did not silence LSP1_NODISCARD under -std={std}:\n{result.stderr}"


def test_a_void_cast_does_not_silence_the_gnu_fallback_under_gcc():
    """Under GCC's C11 fallback a `(void)` cast must NOT hide a dropped result.

    This is the semantic trap the header documents: `[[nodiscard]]` is silenced
    by a `(void)` cast, `__attribute__((warn_unused_result))` is not, so under the
    C11 floor a call site has to bind the value rather than cast it away.

    Pinned for GCC only, and deliberately so. "GNU attribute => `(void)` always
    warns" is FALSE for Clang, which accepts the cast here; asserting that across
    every GCC/Clang compiler is what made this test wrong. Under a real C23
    standard the header takes `[[nodiscard]]` and the cast *is* silent, which is
    also asserted below rather than skipped.
    """
    # Probe the compiler this test actually compiles with (see _cc_bin), never a
    # different one that merely happens to be on PATH.
    probe = _cc("-dM", "-E", "-x", "c", "-", stdin="")
    is_gcc = "__GNUC__" in probe.stdout and "__clang__" not in probe.stdout
    if not is_gcc:
        pytest.skip("the GNU-attribute void-cast behaviour is pinned for GCC, not Clang")

    source = textwrap.dedent("""
        #include "lsp1.h"
        int main(void) { (void)lsp1_channel_dtype(0); return 0; }
    """)
    fallback = [std for std in _stds(*C11_STDS, *C23_STDS) if not _is_real_c23(std)]
    assert fallback, "no standard reaches the C11 fallback branch on this compiler"
    for std in fallback:
        result = _compile(source, std, warnings_as_errors=False)
        combined = result.stdout + result.stderr
        assert "ignoring return value" in combined, (
            "GCC's C11 fallback stopped warning on a bare (void) cast; if the header "
            f"now always uses [[nodiscard]], update this test. Output: {combined}")


def test_a_void_cast_does_silence_the_standard_attribute_under_real_c23():
    """The other half of the divergence: [[nodiscard]] *is* silenced by `(void)`."""
    real_c23 = [std for std in _stds(*C23_STDS) if _is_real_c23(std)]
    if not real_c23:
        pytest.skip("no compiler reaches the real C23 [[nodiscard]] branch here")
    source = textwrap.dedent("""
        #include "lsp1.h"
        int main(void) { (void)lsp1_channel_dtype(0); return 0; }
    """)
    for std in real_c23:
        result = _compile(source, std, warnings_as_errors=False)
        assert "ignoring return value" not in (result.stdout + result.stderr), (
            "the standard [[nodiscard]] should be silenced by a (void) cast")


@pytest.mark.parametrize("std", ("c++11", "c++14", "c++17", "c++20"))
def test_the_header_is_still_valid_cpp(std):
    """The header is @cImport'ed and #included from C++ workers, in every mode.

    The result is bound rather than (void)-cast: under C++11/14 the header selects
    __attribute__((warn_unused_result)), which - unlike [[nodiscard]] - rejects a
    (void) cast, so a cast would fail -Werror there.

    Covers the regression that LSP1_STATIC_ASSERT once had: `_Static_assert` is a
    C keyword C++ does not have, so the C11 branch was a hard error in *every*
    C++ mode — including C++17, the one the original test used. Each mode is
    checked separately because the macro picks a different spelling per standard.
    """
    if shutil.which("c++") is None:
        pytest.skip("no C++ compiler")
    source = textwrap.dedent("""
        #include "lsp1.h"
        LSP1_STATIC_ASSERT(sizeof(int) >= 2);
        int main() { auto cap = lsp1_channel_capacity(nullptr); (void)cap; return 0; }
    """)
    result = subprocess.run(
        ["c++", f"-std={std}", "-Wall", "-Wextra", "-Werror", f"-I{NATIVE}", "-c", "-o", "/dev/null", "-x", "c++", "-"],
        input=source, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("std", ("c++11", "c++14", "c++17", "c++20"))
def test_a_false_static_assert_still_fails_in_cpp(std):
    """The C++ spelling must still refuse a false assertion, not silently compile."""
    if shutil.which("c++") is None:
        pytest.skip("no C++ compiler")
    source = textwrap.dedent("""
        #include "lsp1.h"
        LSP1_STATIC_ASSERT(sizeof(int) == 99);
        int main() { return 0; }
    """)
    result = subprocess.run(
        ["c++", f"-std={std}", "-I{NATIVE}", "-fsyntax-only", "-x", "c++", "-"],
        input=source, capture_output=True, text=True)
    assert result.returncode != 0, f"a false LSP1_STATIC_ASSERT compiled under -std={std}"


@pytest.mark.parametrize(("std", "expect_standard_attribute"),
                         (("c++11", False), ("c++14", False), ("c++17", True), ("c++20", True)))
def test_nodiscard_spelling_follows_cpp17_exactly(std, expect_standard_attribute):
    """C++11/14 must take the GNU attribute; C++17+ must take [[nodiscard]].

    The C++17 threshold is load-bearing and easy to remove by accident: GCC accepts
    `[[nodiscard]]` as an extension under -std=c++11/-std=c++14, so relaxing the
    guard to "any C++" still compiles on GCC while strict Clang diagnoses the
    attribute there and -Werror turns that into a build failure. Asserting the
    selected spelling catches that on a GCC-only host, where compiling with -Werror
    cannot, because GCC is permissive about the extension.
    """
    if shutil.which("c++") is None:
        pytest.skip("no C++ compiler")
    result = subprocess.run(
        ["c++", f"-std={std}", "-I", str(NATIVE), "-dM", "-E", "-x", "c++", "-"],
        input="#include \"lsp1.h\"\n", capture_output=True, text=True)
    line = next((ln for ln in result.stdout.splitlines()
                 if ln.startswith("#define LSP1_NODISCARD ")), None)
    if line is None:
        pytest.skip(f"-std={std} not accepted by the C++ compiler here")
    uses_standard = "[[nodiscard]]" in line
    assert uses_standard is expect_standard_attribute, (
        f"-std={std} selected {line!r}; expected the "
        f"{'standard' if expect_standard_attribute else 'GNU'} attribute "
        "(C++11/14 must use the GNU attribute or strict Clang -Werror breaks)")


def test_the_abi_offsets_are_asserted_in_the_source():
    """The asserts are the guard; their absence would let a layout change ship silently."""
    source = SOURCE.read_text()
    assert "LSP1_STATIC_ASSERT(OFF_MAGIC == 0)" in source
    assert "LSP1_STATIC_ASSERT(OFF_WSEQ == 64)" in source
    assert "LSP1_STATIC_ASSERT(OFF_RSEQ == 128)" in source
    assert "LSP1_STATIC_ASSERT(LSP1_HEADER_SIZE == 4096u)" in source
