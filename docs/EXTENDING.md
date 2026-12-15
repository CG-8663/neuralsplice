# Extending NeuralSplice — the four seams

NeuralSplice grows through four isolated-package seams. Each seam owns a fixed set
of paths, a frozen contract, and a verification recipe. A contribution that
touches only its seam's paths verifies with one command:

```sh
make -C layer-splice/native liblsp1.so
git diff origin/main...HEAD > /tmp/pr.diff
# Install composer editable from this trusted checkout or use python3 tools/splice_verify_pr.py.
splice verify-pr --diff /tmp/pr.diff --seam engine --engine myengine \
    --model "$MODEL" --layers "$LAYERS" --prompt-ids 3,5,7 --steps 8 --receipt /tmp/verify.json
```

Run only in a trusted checkout: this executes the **checked-out** implementation and tests;
the diff selects files, it is not applied. Engine verification refuses a missing or unrelated
worker, and checks actual split vs uncut output in both orders. This is not independent
model validation or a speed measurement. Non-engine seams run their own tests plus
smoke-engine protocol checks. A packaged install outside the checkout never executes
scripts from the current directory.

| Seam | Paths | Contract | Unit tests |
|------|-------|----------|------------|
| `engine` | `layer-splice/layersplice/engines/`, `layer-splice/native/backends/` | frozen lsp1 worker CLI (below) | `layer-splice/tests/unit` |
| `kv` | `xkv-bridge/xkv/` | xkv wire frames + `Descriptor` | `xkv-bridge/tests/unit` |
| `steering` | `layer-splice/native/splice-core/src/rules.zig` | `nextDepth` | `zig build test` |
| `tier2` | `layer-splice/tier2-ane/`, `native/splice-core/src/tier2_*` | 4 KiB `tier2_shm.h` ABI | `layer-splice/tests/unit/test_tier2_ane.py` |

Core files are not seam territory: `layer-splice/layersplice/{adapters,
auto_router,planner,mailbox}.py`, `splice_cli.py`, `xkv-bridge/xkv/{wire,
transport,node}.py`, `splice-core/src/{driver,door,component_router}.zig`.
Changing those is a design discussion first (open a proposal PR that only
edits `docs/SPLICE-REQUIREMENTS.md`), because every seam depends on them
staying frozen.

---

## Seam 1 — a new engine over the lsp1 SHM ABI

Every engine speaks the same frozen worker CLI (see
`layersplice/adapters.py`):

```
<worker> --model <path> --layers lo:hi --session <sid>
         --chan-in <name> --chan-out <name>
         [--first] [--last] [--hop --parts attn|mlp
          --chan-hop-in <n>|--chan-hop-out <n> --chan-out2 <n>]
         [--chan-kv <n> | --chan-kv-in <n>]
         [--ready-file <path>] [--report <path>]
```

Register `layer-splice/layersplice/engines/myengine.engine.json` containing
`{"worker":"myengine_backend.py"}`. The script must be adjacent and implement
the CLI above. Here is a runnable **protocol fixture** delegating to the existing
CPU smoke backend; replace the backend before claiming model support.

```python
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from layersplice import lsp1py as lp
from layersplice.ls_worker_gpu import main

if __name__ == "__main__":
    sys.argv.extend(["--engine", "smoke"])
    main()
```

For this fixture set `LAYERS=4` and `MODEL` to a file containing
`{"n_layer":4,"n_embd":8,"n_vocab":16,"seed":7}`. For a C backend implement
`ls_engine.h` in `native/backends/ls_myengine.c`, declare `{"bin":"ls-worker-myengine"}`
instead, and use the same command. The verifier rebuilds that target with make.
Use a real model, layer count and prompt IDs for actual engines. Unset worker path
overrides; one engine per change. New dependency-specific build recipes need a core review.

## Seam 2 — a new KV / recurrent-state translator in xkv-bridge

Translators move one engine's recurrent state into canonical XKV wire
frames (`xkv/wire.py` `Descriptor` + `codecs.py` quantizers) and back.

Copy-paste template — `xkv-bridge/xkv/engines/mytranslator.py`:

```python
"""myengine KV <-> canonical XKV wire."""
from ..desc import Descriptor            # canonical descriptor
from .. import codecs                    # quantizer table

def export_kv(state, desc: Descriptor) -> bytes:
    """Engine state -> wire frames. Quantize with codecs, never ad-hoc:
    the descriptor's per-layer dtype names must match what you emit."""
    ...

def import_kv(frames: bytes, desc: Descriptor):
    """Wire frames -> engine state. Validate the descriptor before use:
    wrong n_layer/n_embd/head_dim must raise ValueError, not misread."""
    ...
```

Rules: declare the descriptor you emit (the composer parses replies with
`Descriptor.from_json`, and a service that moved state it cannot describe
fails the request); keep layouts in `engines/`, never in
`wire.py`/`codecs.py`; add your layout to the known-layout list in
`tools/matched_gguf.py` only if it is a real GGUF layout, otherwise mark it
replay-only.

## Seam 3 — a new Neural Reflex steering rule in splice-core

The live heuristic calls `nextDepth` in `layer-splice/native/splice-core/src/rules.zig`
after coherence and pressure checks. Edit that function directly. It receives
`*const MetaFeatures`, current depth, positive maximum depth, low/high margin
flags and blended acceptance. Return a depth in `1..max_k`; do not allocate or
perform I/O. No build registration is required. Add a `test "depth rule ..."`
exercising the change. `--seam steering` requires a passing matching test and
runs `zig build test` including integrated policy tests.

`nextDepth` is the `on`-mode heuristic (with or without SPLM weights). The
other `--metacontroller` modes treat it differently: `shadow` still runs the
full policy and traces its decision but returns the static baseline, so a
rules change shows up in shadow traces without steering; `online` replaces
the heuristic with the learned bandit (`--mc-state` persists its tables);
`off` disables the metacontroller. A `nextDepth` change therefore steers `on`
deployments and shadows `shadow` ones; the bandit is out of scope for this
seam.

## Seam 4 — a new Neural Conductor advisory model over `tier2_shm.h`

Neural Conductor NPU/ANE workers publish advisories through the 4 KiB seqlock region
(`tier2_shm.h`, mirrored byte-for-byte by `tier2_ane/shm_bridge.py` and
translate-c'd into `tier2_bridge.zig`). The ABI is frozen
(`_Static_assert` sizes); a new model changes the weights/decision policy,
not the layout.

Copy-paste template — `layer-splice/tier2-ane/tier2_ane/my_model.py`:

```python
"""A Neural Conductor advisory model: telemetry window -> Advisory."""
from .shm_bridge import Tier2Advisory

class MyModel:
    def decide(self, window) -> Tier2Advisory:
        # same field rules as the prototype: valid_until_step bounded,
        # backend_kind honest (CPU_REF when no ANE), fail-open consumers
        ...
```

Fail-open TTL rules you must keep (enforced by the Neural Reflex reader):
odd/zero seqlock -> discard; `current_step > valid_until_step` -> discard;
the reader never blocks or allocates; torn and stale fallbacks are counted.

## Verification recipe (non-engine seams)

```sh
git diff origin/main...HEAD > /tmp/pr.diff
python3 tools/splice_verify_pr.py --diff /tmp/pr.diff --seam steering \
    --receipt /tmp/verify.json && echo OK
```

Stages: `boundary` -> `unit` -> `parity` -> `abba`. The receipt records each
stage; CI and reviewers read the same file. A stage that cannot run on your
machine (zig toolchain missing) fails honestly with the command to install —
it is never silently skipped.
