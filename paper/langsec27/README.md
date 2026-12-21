# LangSec 2027 Submission Draft

Manuscript targeting the **13th IEEE S&P Workshop on Language-Theoretic Security (LangSec 2027)** (Special Theme: *LangSec with AIxFM*).

- **Venue:** IEEE CS Security & Privacy Workshops (May 20, 2027, Montreal, Canada)
- **CFP:** `http://langsec.org/spw27/cfp.pdf`
- **Submission deadline:** January 22, 2027 (AoE)
- **Format:** Official IEEE two-column conference template (`\documentclass[conference]{IEEEtran}`), not anonymized, 8 to 10 pages (camera-ready limit: 10 pages)
- **Files:**
  - `main.tex`: IEEEtran manuscript source
  - `references.bib`: BibTeX bibliography

## Building the PDF

With `tectonic` (recommended, fetches `IEEEtran.cls` and packages automatically):

```bash
cd paper/langsec27
tectonic main.tex
```

With TeX Live (`pdflatex` + `bibtex`):

```bash
cd paper/langsec27
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
```

## Verifying the Underlying Formal Artifacts

Every theorem name, source pin, error code, and test count cited in `main.tex` maps directly to checked-in repository artifacts:

```bash
# 10 SHA-256 production source pins
python3 formal/lean/verify_pin.py

# 44 Lean 4.35.0 theorems + TwinAudit contract/axiom check + leanchecker
(cd formal/lean && python3 verify.py && python3 tests/verify_regressions.py)

# Bounded TLA+ safety/liveness + 3 planted-bug falsifications
python3 -m pytest formal/test_spec_fabric_rollback.py

# XKV1 wire/descriptor negative-control suite + OECP-1 conformance tests
(cd xkv-bridge && python3 -m pytest tests/unit/test_wire.py tests/unit/test_desc.py)
(cd oecp && python3 -m pytest tests)
(cd layer-splice && python3 -m pytest tests/unit/test_tie_guard_trim.py)
```
