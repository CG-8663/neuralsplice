# sandrune v0.4.0 on Bonsai-27B Q1_0: M1 Max and M4 Max, Linux Vulkan

**Date:** 2026-12-17, 06:16 to 06:50 CST
**Lane:** agent. Closes #11130 / #11131 (the Max-chip Vulkan comparison promised on 2026-12-10).
**Engine:** [KyaniteLabs/SandRunes](https://github.com/KyaniteLabs/SandRunes) `v0.4.0`, commit `0988f87195ce0c43df9a7b27baa4bbca307abaa6`, MIT.
**Model:** `prism-ml/Bonsai-27B-gguf`, `Bonsai-27B-Q1_0.gguf`, 3,803,452,480 bytes,
sha256 `17ef842e47450caeb8eaa3ebfbbab5d2f2278b62b79be107985fb69a2f819aa0`.
**Method:** `tools/sandrune/sandrune bench --compare-stock`, defaults (`--pp 16,512 --tg 64 --reps 3`, `-ngl 99 -fa 1`),
two ON/OFF pairs per machine, four legs per machine, every leg exit 0.

## What this measures, and what it does not

`--compare-stock` runs **one binary twice**: with sandrune's Vulkan kernels switched on, then with them switched off
by environment variable (`GGML_VK_DISABLE_AGX_TUNING`, `..._Q1_0_POPCNT`, `..._Q1_0_SB8`, `..._MMID_BATCH`,
`..._COOPMAT`, `SANDRUNE_DISABLE_PUSH_DESCRIPTORS`, `SANDRUNE_DISABLE_UMA_FADVISE`).
It is sandrune-on against sandrune-off **inside sandrune**. It is not a comparison against upstream `llama.cpp`,
and no number here should be read as one. `--coopmat` was not used on either machine.

## Result

Tokens per second, mean of the two pairs. Full per-leg figures with spread are in `m1-max/analysis.txt` and `m4-max/analysis.txt`.

| | M1 Max, 32 GPU cores, 400 GB/s | M4 Max, 32 GPU cores, 546 GB/s | M4 / M1 |
|---|---:|---:|---:|
| decode `tg64`, sandrune on | 33.41 | 47.65 | **1.426x** |
| decode `tg64`, sandrune off | 9.94 | 33.45 | 3.365x |
| prefill `pp512`, sandrune on | 113.55 | 216.56 | 1.907x |
| prefill `pp512`, sandrune off | 59.09 | 170.11 | 2.879x |
| **sandrune gain, decode** | **3.36x** | **1.43x** | |
| **sandrune gain, prefill** | **1.92x** | **1.27x** | |
| achieved weight-stream rate, on | 127 GB/s (31.8 % of peak) | 181 GB/s (33.3 % of peak) | |
| achieved weight-stream rate, off | 38 GB/s (9.5 % of peak) | 127 GB/s (23.3 % of peak) | |

Run-to-run spread between the two pairs: at most 0.22 % on M1 Max; at most 1.29 % on M4 Max for decode and the
on-arm prefill. One figure is noisier: M4 Max off-arm `pp512` is 173.49 ± 0.15 and 166.72 ± 2.74, a 4.06 % spread.

## Reading

1. **With sandrune's kernels on, decode follows memory bandwidth.** The two machines have the same GPU core count.
   The M4 Max has 1.365x the bandwidth and decodes 1.426x faster. It reaches the same share of each chip's peak
   (31.8 % and 33.3 %).
2. **The sandrune gain shrinks on the newer chip: 3.36x to 1.43x.** Most of what sandrune recovers on the M1 Max is
   how slowly the generic kernels run there (9.5 % of peak). On the M4 Max the same generic kernels already reach
   23.3 % of peak, so there is less left to recover.
3. **For the question behind the ask** (does decode scale with extra GPU cores, or stay bandwidth bound): on this
   model and quant it follows bandwidth, not core count. Core count was held equal and decode still rose with
   bandwidth, in both arms.

## Limits

- Two machines, one model, one quant. `Q1_0` is a 1.58-bit ternary format: the lightest-weights case, and the most
  favourable one for a bandwidth-bound reading. A 4-bit model carries about 2.5x the weight bytes per token and
  could reach the bandwidth ceiling outright; that was not measured.
- The off-arm's 3.37x cannot be explained by bandwidth alone (1.365x). The rest is unexplained. Candidates are the
  newer GPU generation's clocks or scalar throughput in the same shaders. Not tested.
- Weight-stream rate assumes each weight is read once per token and ignores KV-cache traffic: an upper bound.
- Kernel builds differ (`7.3.0-6-2-egpu-ARCH` on M1 Max, `7.3.0-11-1.1-ARCH` on M4 Max). Mesa is the same version
  on both: `mesa-aurora 1:26.3.0_devel.20261201.234660`.
- Three repetitions per leg, two pairs per machine.
- Not run: M2 Max (this lane was not on that host's grant list), M5 Max, `--coopmat`, any version after v0.4.0.
  Upstream was at v0.7.0 on the day of this run.

## Machines

| | M1 Max | M4 Max |
|---|---|---|
| host | `m1max-host-linux` | `clempe-apple-macbookpro` |
| chip | `Apple M1 Max (G13C C0)` | `Apple M4 Max (G16C B1)` |
| kernel | `7.3.0-6-2-egpu-ARCH` | `7.3.0-11-1.1-ARCH` |
| boot ID | `183f8cee-b552-4a4e-a1e0-a2409800814f` | `ddd2a0a3-f058-473b-b90f-e99b019f9027` |
| device pin | `VK_DRIVER_FILES=asahi_icd.aarch64.json` | same |
| other GPU work during legs | none (desktop session present throughout) | none |

Both machines expose other Vulkan devices (the M1 Max host also has an RTX 5060 Ti). The asahi ICD was pinned for
every leg so the loader saw only the Apple GPU; `m1-max/vulkaninfo-asahi-summary.txt` and `m4-max/list-devices.txt`
are the proof.

## Files

- `m1-max/`, `m4-max/`: `bench-pair1.log`, `bench-pair2.log` (raw `--compare-stock` output), `identity.txt`,
  `guard*.txt`, `model-sha256.txt`, `binary-sha256.txt`, `analysis.txt`.
- `stage.sh`, `bench.sh`: M1 Max build and bench. `stage-m4.sh`, `bench-m4.sh`: M4 Max build and bench.
- `SPIRV-HeadersConfig.cmake`, `SPIRV-HeadersConfigVersion.cmake`: the M4 Max lacks Arch's `spirv-headers`
  package, whose only addition over the upstream headers is a CMake config. These two files reproduce it; nothing
  was installed on the host.
- `sandrune-analyze.py`: derives the tables from the logs. Run `python3 sandrune-analyze.py m1-max --peak-gbs 400`.
- `sha.txt`: sha256 of every file here.

## Reproduce

```sh
git clone --depth 1 --branch v0.4.0 https://github.com/KyaniteLabs/SandRunes src
cmake -B build-sandrune -S src -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON -DBUILD_SHARED_LIBS=ON
cmake --build build-sandrune -j 8
curl -fL -o Bonsai-27B-Q1_0.gguf https://huggingface.co/prism-ml/Bonsai-27B-gguf/resolve/main/Bonsai-27B-Q1_0.gguf
echo "17ef842e47450caeb8eaa3ebfbbab5d2f2278b62b79be107985fb69a2f819aa0  Bonsai-27B-Q1_0.gguf" | sha256sum -c
export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/asahi_icd.aarch64.json
./src/tools/sandrune/sandrune bench --compare-stock Bonsai-27B-Q1_0.gguf
```
