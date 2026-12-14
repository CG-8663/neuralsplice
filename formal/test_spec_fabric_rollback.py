import shutil
import subprocess
from pathlib import Path

import pytest

FORMAL = Path(__file__).parent
MODEL = (FORMAL / "SpecFabricRollback.cfg").read_text()


def tlc(directory: Path, config: str) -> str:
    shutil.copy(FORMAL / "SpecFabricRollback.tla", directory)
    (directory / "model.cfg").write_text(config)
    result = subprocess.run(
        [FORMAL / "tlc.sh", "-config", "model.cfg", "-metadir", directory / "states", "SpecFabricRollback.tla"],
        cwd=directory,
        capture_output=True,
        check=False,
        text=True,
        timeout=600,
    )
    return result.stdout + result.stderr


def test_the_protocol_is_lossless_rolls_back_and_finishes(tmp_path):
    output = tlc(tmp_path, MODEL)
    assert "Model checking completed. No error has been found." in output, output[-4000:]


@pytest.mark.parametrize("bug", ["RollbackBug", "DedupBug", "StaleVerdictBug"])
def test_each_protocol_bug_changes_what_the_user_receives(tmp_path, bug):
    assert f"{bug} = FALSE" in MODEL
    constants = MODEL.partition("INVARIANTS")[0].replace(f"{bug} = FALSE", f"{bug} = TRUE")
    output = tlc(tmp_path, constants + "INVARIANTS\n    DraftLossless\n")
    assert "Error: Invariant DraftLossless is violated." in output, output[-4000:]
