#!/usr/bin/env python3
"""Run the paper/THESIS_LOCK.md invariants on paper/neuralsplice.tex."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sync_paper_tables import ROOT, check_thesis_lock  # noqa: E402

if __name__ == "__main__":
    try:
        check_thesis_lock(ROOT)
    except ValueError as error:
        sys.exit(f"thesis lock: {error}\n")
    print("thesis lock: ok")
