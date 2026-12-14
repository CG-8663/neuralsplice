# CloudRift fast stage

`tools/cr-fast-stage.sh` stages the cached splice runtime on an ephemeral
CloudRift/SSH Linux VM in seconds instead of repeating the cold build and
large model upload.

The split is deliberate:

- Private runtime bundle: uploaded directly over SSH through
  `tools/cr-push.sh` as a small tarball.
- Public base weights: pulled on the VM from Hugging Face. No private NeuralSplice
  code, private weights, prompts, traces, or receipts are uploaded to a public
  host.
- VM lifecycle: provisioning, the mandatory auto-terminate timer, metering,
  scratch wipe, and termination stay explicit operator steps. The runner does
  not keep a CloudRift lease alive.

## Runtime bundle layout

The local bundle is a directory, not a checked-in artifact:

```text
splice-runtime/
  setup.sh
  bin/
    ls-worker-llamacpp
    splice-core
    worker-env.sh
  lib/
    libllama.so*
    libggml*.so*
  scripts/            # optional harness scripts
```

`bin/worker-env.sh` sets `LD_LIBRARY_PATH` to the bundled `lib/` before
executing `ls-worker-llamacpp`, so the runtime can run on the VM's older glibc
without patchelf or a cold build.

## Stage a VM

```bash
tools/cr-fast-stage.sh \
  -H USER@VM \
  -b /path/to/splice-runtime \
  -m 'HF_ORG/HF_REPO:FILE.gguf' \
  -m 'HF_ORG/HF_REPO:OTHER_FILE.gguf:models/drafter.gguf'
```

For an optional CUDA backend build on the VM, pass the patched llama.cpp
source tarball:

```bash
tools/cr-fast-stage.sh -H USER@VM -b /path/to/splice-runtime \
  -s /path/to/patched-llama-src.tgz -m 'HF_ORG/HF_REPO:FILE.gguf'
```

Use `SSH_OPTS` for non-default SSH flags and `HF_TOKEN` only if a public HF
file requires authentication.

## What the runner verifies

- The bundle tarball is chunked across `cr-push` streams and sha256-verified.
- `setup.sh` runs on the VM and can build the CUDA backend when `-s` is set.
- Both binaries are executable and have no unresolved `ldd` entries.
- Each requested public GGUF exists locally as a non-empty file after download.

This was the staging path used by the CloudRift run: a ~12 MB runtime
bundle plus public HF weight pulls replaced the earlier 17.9 GB private upload
and 10-minute cold build.
