"""CPU smoke: python state_io.py XKV_LLAMA_TOOL MODEL.gguf"""

import json
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def main(tool, model):
    with tempfile.TemporaryDirectory() as tmp:
        prompt = Path(tmp, "tokens")
        state = Path(tmp, "state")
        ids = struct.pack("<3I", 40, 1079, 311)
        export = [tool, "export", model, prompt, state, "16", "q8_0", "q8_0", "on"]
        prompt.write_bytes(ids + b"\x00")
        bad = subprocess.run(export, capture_output=True)
        assert bad.returncode == 2 and not state.exists(), bad.stderr[-512:]
        prompt.write_bytes(ids)
        expected = json.loads(subprocess.check_output(export))
        assert state.stat().st_size == expected["state_bytes"] > 0
        load = [tool, "import", model, state, str(expected["next"]), *export[5:]]
        actual = json.loads(subprocess.check_output(load))
        assert len(actual["tokens"]) == 16 and actual["tokens"] == expected["tokens"]


if __name__ == "__main__":
    main(*sys.argv[1:])
