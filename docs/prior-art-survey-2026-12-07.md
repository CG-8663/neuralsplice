# Prior-Art Survey: Heterogeneous Silicon Meta-Runtimes & Cross-Engine LLM Composition (arXiv 2022–2026 + GitHub)

**Date:** 2026-12-07  
**Research Question:** *Has anyone proposed or developed a mechanism for a meta-runtime / heterogeneous silicon composer that sits ABOVE multiple local AI inference engines and automatically composes/splits ONE LLM inference execution across heterogeneous accelerators and/or mixed backends per stage or op (e.g., Apple ANE drafting for GPU verify, or Metal + Vulkan + CUDA across mixed-vendor GPUs over 100GbE, or op-level kernel routing across backends like Emmy/Strata/llama.cpp/MLX/oMLX with token-exact parity)?*

---

## Executive Verdict

**No existing academic paper or open-source system solves this end-to-end.**

Prior art is fractured into **four disconnected islands**:
1. **Same-SoC NPU+GPU Co-Execution** (single monolithic custom runtime on one OS/vendor; never sits above existing engines; no Linux ANE).
2. **Distributed Heterogeneous Inference** (either datacenter CUDA-only `vLLM`/`PyTorch`, or single-engine `llama.cpp`/GGML over TCP, or layer-sliced P2P pipelines like `Parallax` without cross-engine KV-cache mobility or token-parity guarantees).
3. **KV-Cache Disaggregation & Transfer Middleware** (`LMCache`, `Mooncake`, `NIXL` — strictly CUDA/HIP datacenter engines like `vLLM`/`SGLang`/`TensorRT-LLM`; zero support for `MLX`/`oMLX`, `llama.cpp`, `Strata`, or Vulkan/Metal cross-engine translation).
4. **Local Launchers, Routers & Static Compiler Stacks** (`llama-swap`, `LocalAI`, `LiteLLM`, `omarchy-local-ai`, `0xSero` recipe-kit, `IREE`, `ExecuTorch`, `ONNX Runtime`) — either request-level HTTP proxies that route one whole request to one engine using static recipes, or ahead-of-time graph compilers that replace engines rather than composing pre-existing best-in-class runtimes.

**Key takeaway:** A hardware-probed **meta-runtime composer** sitting *above* `oMLX`/`mlx-omarchy`, `llama.cpp`, `vLLM`+`Emmy`, `Strata`, and Linux `omarchy-ane` — combining (1) **cross-engine asymmetric speculative decoding** (ANE→GPU intra-Mac and fast small-VRAM dGPU→large-UMA Mac over 100GbE), (2) a **canonical cross-engine KV-cache wire format + layout/RoPE/quant translator** over 100GbE RoCE, and (3) **receipt-backed silicon probing with a deterministic "Same tokens first" parity gate** — is genuinely novel and directly publishable.

---

## 1. arXiv Prior Art (2022–2026)

### 1.1 Same-SoC NPU + GPU Co-Execution & Apple Silicon ANE Runtimes

| Paper / System | arXiv ID / Venue | Mechanism | Concrete Limitations vs. Meta-Composer Goal |
|---|---|---|---|
| **HAWK** (*Heterogeneity-Aware KV Cache Transfer for Efficient GPU-NPU Phase-Disaggregated LLM Inference*) | [arXiv:2610.29873](https://arxiv.org/abs/2610.29873) (Oct 2026) | Phase-disaggregates compute-heavy prefill (GPU) and memory-bound decode (NPU) using custom RDMA and tensor-layout-aware KV buffer allocation. | Targets datacenter GPU–NPU pairs inside a unified serving stack; does not bridge heterogeneous local engines (`MLX`, `llama.cpp`, `vLLM`, `Strata`) or consumer multi-vendor fabrics (Metal/Vulkan/CUDA). |
| **BaseRT** (*Best-in-Class LLM Inference on Apple Silicon via Native Metal*) | [arXiv:2607.00501](https://arxiv.org/abs/2607.00501) (Jul 2026) | Native Metal engine with chip-specific kernel fusion and Apple Silicon neural/tensor accelerator use; surveys hybrid Metal+ANE runtimes like `uzu`. | macOS Metal-only single engine; no Linux Vulkan/Honeykrisp, no multi-vendor/networked composition, no meta-orchestration above external engines. |
| **Apple Neural Engine: Architecture, Programming, and Performance** | [arXiv:2606.22283](https://arxiv.org/abs/2606.22283) (Jun 2026) | Hardware characterization, roofline models, and ANE vs. GPU vs. CPU energy/throughput comparison across M1–M5. | Characterization study, not a cross-engine composer. macOS-focused. |
| **BIDENT** (*Heterogeneous Operator-level Mapping for Efficient Edge Inference*) | [arXiv:2606.05271](https://arxiv.org/abs/2606.05271) (Jun 2026) | Formulates operator-to-PU (CPU/GPU/NPU) assignment as a shortest-path problem on a weighted execution graph; evaluated on Intel Core Ultra SoC (up to 1.60× single-model speedup). | Single-SoC edge runtime (Intel Core Ultra); does not span networked multi-vendor GPUs or compose independent third-party LLM engines. |
| **NPUMoE** (*Efficient Mixture-of-Experts LLM Inference with Apple Silicon NPUs*) | [arXiv:2604.18788](https://arxiv.org/abs/2604.18788) (Apr 2026) | Offloads static dense/expert blocks to Apple Silicon ANE while falling back to CPU/GPU for dynamic top-k routing and scatter/gather; cuts long-context prefill latency/energy. | macOS single-machine bespoke MoE runtime; no cross-engine KV sharing, no speculative cross-device execution, no Linux ANE. |
| **Orion** (*Characterizing and Programming Apple's Neural Engine for LLM Training and Inference*) | [arXiv:2603.06728](https://arxiv.org/abs/2603.06728) (Mar 2026) | Bypasses CoreML via private macOS APIs (`_ANEClient`/`_ANECompiler`), lowers custom IR to MIL with zero-copy `IOSurface` I/O for direct ANE inference & training. | ANE-only macOS runtime (`mechramc/Orion`); does not orchestrate GPU+ANE concurrently or bridge to MLX/llama.cpp/Vulkan. |
| **Agent.xpu** (*Efficient Scheduling of Agentic LLM Workloads on Heterogeneous SoC*) | [arXiv:2506.24045](https://arxiv.org/abs/2506.24045) (Jun 2025) | Offline Heterogeneous Execution Graph (HEG) + online elastic-kernel scheduler mapping concurrent agentic LLM tasks across unified-memory CPU/iGPU/NPU. | Single-SoC scheduler; does not unify independent engines or networked cross-vendor GPUs; no cross-engine token-parity gate. |
| **HeteroLLM / HeteroInfer** (*Characterizing Mobile SoC for Accelerating Heterogeneous LLM Inference*) | [arXiv:2501.14794](https://arxiv.org/abs/2501.14794) (SOSP '25) | Layer- and tensor-level mobile GPU+NPU co-execution (`Hetero-tensor` during decode lifts effective BW from 43.3→59.5 GB/s) via unified-memory fast sync; 1.34×–6.02× speedup. | Mobile Android SoC custom C++ engine only; requires owning all kernels inside one runtime; no multi-vendor cluster or external-engine composition. |
| **llm.npu / mllm-NPU** (*Fast On-device LLM Inference with NPUs*) | [arXiv:2407.05858](https://arxiv.org/abs/2407.05858) (Jul 2024) | Prompt chunking, parallel CPU/GPU shadow outlier execution, and out-of-order block scheduling to accelerate mobile NPU prefill. | Mobile Qualcomm/Android NPU runtime only; prefill-centric; single bespoke engine. |
| **PowerInfer-2** (*Fast Large Language Model Inference on a Smartphone*) | [arXiv:2406.06282](https://arxiv.org/abs/2406.06282) (Jun 2024) | Decomposes matmuls into neuron clusters; routes dense active clusters to NPU/GPU and sparse clusters to CPU with segmented flash/DRAM neuron cache. | Smartphone flash-offload engine reliant on activation sparsity predictors; single custom runtime, no multi-engine or multi-node composition. |

---

### 1.2 Heterogeneous & Cross-Accelerator Speculative Decoding

| Paper / System | arXiv ID / Venue | Mechanism | Concrete Limitations vs. Meta-Composer Goal |
|---|---|---|---|
| **Mirror-SD** (*Mirror Speculative Decoding: Breaking the Serial Barrier in LLM Inference*) | [arXiv:2510.13161](https://arxiv.org/abs/2510.13161) (Apple, Oct 2025) | Runs draft on NPU and target verify on GPU concurrently in a bidirectional pipeline (draft speculates forward; target speculates correction branches) + multi-token Speculative Streaming; 2.8×–5.8× wall-time speedup on 14B–66B models. | **Closest conceptual prior art for NPU+GPU spec-decode**, but requires co-trained/streaming draft heads and Apple internal stack; no open-source release, no cross-engine decoupling (e.g., `omarchy-ane` → `mlx-omarchy`/`oMLX`), and no inter-node dGPU→Mac over 100GbE. |
| **sd.npu** (*Accelerating Mobile Language Model via Speculative Decoding and NPU-Coordinated Execution*) | [arXiv:2510.15312](https://arxiv.org/abs/2510.15312) (Oct 2025) | Pipelined graph loading during chunked prefill + NPU-centric retrieval speculative decoding with in-context logit calibration for mobile RAG; 1.06×–3.81× speedup. | Retrieval/RAG-specific mobile smartphone NPU runtime; not a general cross-engine draft/verify composer. |
| **SD-HC** (*Breaking the Draft-Verify Barrier: Heterogeneous Speculative Decoding on AI PCs*) | OpenReview / ACL ARR | Overlaps draft and verify across NPU/iGPU/CPU on unified-memory AI PCs with asymmetric prefill and surgical KV rollbacks for ~10B models. | Single-PC unified-memory bespoke runtime; no multi-vendor 100GbE fabric and no composition over third-party engines. |
| **HeteroSpec** (*Leveraging Contextual Heterogeneity for Efficient Speculative Decoding*) | [arXiv:2505.13254](https://arxiv.org/abs/2505.13254) (May 2025) | Dynamically adapts draft depth/verification effort based on token entropy ("contextual heterogeneity"), not hardware heterogeneity. | Algorithmic entropy-adaptive spec-decode; does not address heterogeneous silicon or cross-engine execution. |
| **Dovetail** (*A CPU/GPU Heterogeneous Speculative Decoding for LLM Inference*) | [arXiv:2412.15286](https://arxiv.org/abs/2412.15286) (Dec 2024) | Runs small draft on weak GPU and target verify on stronger CPU (single host) with Dynamic Gating Fusion and reduced transfer granularity. | Single-machine CPU/GPU offload only; single runtime; no NPU, no multi-vendor GPU cluster, no cross-engine protocol. |
| **PipeInfer** (*Accelerating LLM Inference using Asynchronous Pipelined Speculation*) | [arXiv:2407.11798](https://arxiv.org/abs/2407.11798) (Jul 2024) | Asynchronous pipelined speculation + early cancellation across cluster nodes over low-bandwidth interconnects. | Homogeneous single-engine pipeline assumption; no cross-engine or mixed-vendor backend composition. |
| **SpecExec** (*Massively Parallel Speculative Decoding for Interactive LLM Inference on Consumer Devices*) | [arXiv:2406.02532](https://arxiv.org/abs/2406.02532) (Jun 2024) | Builds large draft cache trees to validate big batches in one target forward pass when target weights are offloaded to RAM/SSD. | Single-device RAM/SSD offload optimization; not a heterogeneous multi-accelerator or multi-engine composer. |

---

### 1.3 Distributed Heterogeneous Clusters & Disaggregated Serving

| Paper / System | arXiv ID / Venue | Mechanism | Concrete Limitations vs. Meta-Composer Goal |
|---|---|---|---|
| **HELIX (vLLM fine-grained)** (*HEterogeneous LLM Inference with FleXible and Fine-Grained Partitioning*) | [arXiv:2611.06513](https://arxiv.org/abs/2611.06513) (Nov 2026) | Extends vLLM with operator-granularity subgraph compilation and partitioning across heterogeneous GPUs and hybrid models. | Single-engine (`vLLM`/CUDA) stack; cannot mix MLX, Vulkan, ANE, `llama.cpp`, or `Strata`. |
| **Parallax** (*Efficient LLM Inference Service over Decentralized Environment*) | [arXiv:2509.26182](https://arxiv.org/abs/2509.26182) (Sep 2025) | Two-phase scheduler (water-filling layer placement + request-time pipeline routing) over heterogeneous decentralized GPUs & Apple Silicon Macs (`SGLang` + `MLX`). | Pipeline-parallel activation passing only; no cross-engine KV-cache wire transfer, no op-level routing, quantization-config mismatches between MLX and SGLang, no token-exact parity gate. |
| **Prima.cpp** (*Fast 30-70B LLM Inference on Heterogeneous and Low-Resource Home Clusters*) | [arXiv:2504.08791](https://arxiv.org/abs/2504.08791) (Apr 2025) | Built on `llama.cpp`; introduces Pipelined-Ring Parallelism (PRP) overlapping `mmap` disk I/O + network + compute, plus `Halda` heterogeneity-aware layer scheduler. | Locked inside a single engine (`llama.cpp` fork); cannot invoke `oMLX`, `vLLM`+`Emmy`, `Strata`, or ANE; TCP-oriented home-WiFi assumptions rather than 100GbE RoCE. |
| **High-Throughput LLM Inference on Heterogeneous Clusters** | [arXiv:2504.15303](https://arxiv.org/abs/2504.15303) (Apr 2025) | Configuration optimization and capacity-aware scheduling across heterogeneous enterprise accelerators. | Datacenter cluster scheduler for homogeneous software stack; no cross-engine composition. |
| **HexGen-2** (*Disaggregated Generative Inference of LLMs in Heterogeneous Environment*) | [arXiv:2502.07903](https://arxiv.org/abs/2502.07903) (Feb 2025) | Combines prefill/decode disaggregation with asymmetric TP/PP across heterogeneous GPUs via graph partitioning and max-flow optimization (extends **HexGen**, [arXiv:2311.11514](https://arxiv.org/abs/2311.11514)). | Strictly CUDA/PyTorch homogeneous runtime across mixed NVIDIA GPUs; no cross-vendor APIs (Metal/Vulkan/ANE) or cross-engine KV translation. |
| **Helix (Max-Flow)** (*Serving Large Language Models over Heterogeneous GPUs and Network via Max-Flow*) | [arXiv:2406.01566](https://arxiv.org/abs/2406.01566) (Jun 2024) | Formulates heterogeneous GPU + network placement and request routing as MILP + max-flow over directed weighted graphs. | Datacenter CUDA homogeneous software stack; no cross-engine or consumer NPU/Vulkan/Metal integration. |
| **Lamina** (*Efficient Heterogeneous LLM Decoding with Model-Attention Disaggregation*) | [arXiv:2405.01814](https://arxiv.org/abs/2405.01814) (May 2024) | Splits memory-bandwidth-bound attention onto cheaper memory-optimized devices while keeping FFN/linear layers on high-compute accelerators. | Homogeneous PyTorch/CUDA research prototype; no cross-engine protocol or multi-vendor local stack. |
| **Mélange** (*Cost Efficient LLM Serving by Exploiting GPU Heterogeneity*) | [arXiv:2404.14527](https://arxiv.org/abs/2404.14527) (Apr 2024) | Cost-aware bin-packing across cloud GPU types (A10G/L4/A100/H100) by request size/SLO. | Request-level routing across homogeneous CUDA instances; does not split a single inference across heterogeneous engines. |
| **DistServe** ([arXiv:2401.09670](https://arxiv.org/abs/2401.09670)) & **Splitwise** ([arXiv:2311.18677](https://arxiv.org/abs/2311.18677)) | Jan 2024 / Nov 2023 | Foundational prefill-decode disaggregation across separate GPU pools to decouple TTFT and TPOT SLOs. | Single-engine datacenter CUDA assumption (same KV layout on both sides). |
| **Petals** (*Collaborative Inference and Fine-tuning of Large Models*) | [arXiv:2209.01188](https://arxiv.org/abs/2209.01188) (Sep 2022) | BitTorrent-style decentralized transformer block serving over WAN via PyTorch + Hivemind DHT. | PyTorch/CUDA-centric; high WAN latency; no cross-engine composition or local NPU/Metal/Vulkan orchestration. |

---

### 1.4 KV-Cache Transfer Middleware & Cross-Model KV Translation

| Paper / System | arXiv ID / Venue | Mechanism | Concrete Limitations vs. Meta-Composer Goal |
|---|---|---|---|
| **LMCache** (*An Efficient KV Cache Layer for Enterprise-Scale LLM Inference*) | [arXiv:2510.09665](https://arxiv.org/abs/2510.09665) (Oct 2025) | Modular KV caching middleware with layout connectors supporting `vLLM`, `SGLang`, and `TensorRT-LLM`, backed by RAM/SSD/Redis/Mooncake/NIXL/GDS. | **Only bridges CUDA datacenter engines** (`vLLM`/`SGLang`/`TRT-LLM`). No `MLX`/`oMLX`, no `llama.cpp`, no `Strata`, no Vulkan/Metal/ANE connector, no RoPE/quant-block translation across consumer engines. |
| **Mooncake** (*A KVCache-centric Disaggregated Architecture for LLM Serving*) | [arXiv:2407.00079](https://arxiv.org/abs/2407.00079) (Jul 2024) | Production disaggregated architecture (Kimi) with `Transfer Engine` (`RdmaTransport`, `NvlinkTransport`, `HipTransport`, `TcpTransport`, `NVMeoFTransport`) pooling cluster DRAM/SSD. | Transport layer moves opaque byte buffers between homogeneous CUDA/HIP serving workers; defines no cross-engine KV tensor schema or quantization/RoPE layout translator. |
| **MoT** (*Translating KV Caches Across Heterogeneous LLMs*, [arXiv:2607.28979](https://arxiv.org/abs/2607.28979)), **Closed-Form Linear Mapping** ([arXiv:2608.03893](https://arxiv.org/abs/2608.03893)), **aLoRA** ([arXiv:2512.17910](https://arxiv.org/abs/2512.17910)) | Dec 2025 – Aug 2026 | Learned or closed-form linear projection of KV caches *between different model architectures/sizes* (e.g., Qwen 14B→32B or Llama→Qwen), stripping RoPE for position-free reuse. | Solves **cross-model semantic approximation** (lossy, requires learned translators or accuracy drop), NOT **same-model, cross-engine exact wire translation** (lossless/bit-verified layout + RoPE + quant conversion between `vLLM` ↔ `MLX` ↔ `llama.cpp`). |

---

## 2. GitHub Landscape: Engines, Distributed Runtimes, Routers & Compilers

### 2.1 Local Routers, Launchers & Recipe Aggregators (Sit "Above" Engines, But Stop at Request-Level Routing)

| Repository | What It Actually Does | Where It Stops |
|---|---|---|
| [`mostlygeek/llama-swap`](https://github.com/mostlygeek/llama-swap) | Zero-dependency Go proxy in front of local OpenAI/Anthropic servers; dynamically starts/stops/swaps model processes on demand. | Pure HTTP process-swapper. One request → one static backend command. Zero silicon probing, zero intra-request splitting. |
| [`mudler/LocalAI`](https://github.com/mudler/LocalAI) | Multi-backend local AI gateway wrapping `llama.cpp`, `vLLM`, diffusers, Whisper, etc. via gRPC backend runners. | Model-to-runner dispatch only. Never splits one inference across two runners or translates KV/logits between them. |
| [`ollama/ollama`](https://github.com/ollama/ollama) | User-friendly local runner (built on `llama.cpp`/GGML) with host GPU discovery and automatic CPU/GPU layer offloading across Metal, CUDA, ROCm, Vulkan. | Single-host, single-engine (GGML). Cannot compose `oMLX`, `vLLM`, `Emmy`, or ANE, and has no multi-node/100GbE composition. |
| [`lemonade-sdk/lemonade`](https://github.com/lemonade-sdk/lemonade) | AMD-backed local AI server orchestrating LLMs across GPUs and Ryzen AI NPUs, including **Hybrid Execution** (NPU prefill → iGPU decode via ONNX/OGA) plus `llama.cpp`. | Hybrid NPU+GPU path is tightly coupled to AMD Ryzen AI Windows/OGA stack; does not compose arbitrary multi-vendor engines or span 100GbE clusters. |
| [`BerriAI/litellm`](https://github.com/BerriAI/litellm) | Unified OpenAI-compatible API gateway routing across 100+ cloud/local endpoints with load balancing and fallbacks. | Pure HTTP/API-level routing; blind to silicon, KV caches, and intra-inference execution. |
| [`vllm-project/semantic-router`](https://github.com/vllm-project/semantic-router) | Programmable semantic/complexity decision layer routing prompts to different models/compute tiers inside vLLM ecosystems. | Request-level routing between models; does not split one generation across heterogeneous backends. |
| [`sybil-solutions/local-ai-recipe-kit`](https://github.com/sybil-solutions/local-ai-recipe-kit) & [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) (0xSero) | Hardware-validated local LLM launch recipes + agentic hill-climbing skill for tuning serving flags. | Static/offline recipe curation and single-engine flag tuning; not a live cross-engine meta-runtime. |
| [`omacom/omarchy-local-ai`](https://github.com/omacom/omarchy-local-ai) | Omarchy's local model engine and hardware-validated recipe catalog. | Curated single-engine launch recipes; no live cross-engine composition or multi-accelerator splitting. |

### 2.2 Distributed / Hybrid Local Inference Engines

| Repository | What It Actually Does | Where It Stops |
|---|---|---|
| [`GradientHQ/parallax`](https://github.com/GradientHQ/parallax) | Decentralized P2P pipeline-parallel serving combining patched `SGLang` (CUDA) and custom `MLX` (Apple Silicon) workers over Lattica/Hivemind DHT. | **Closest GitHub prior art to cross-engine execution**, but limited to coarse contiguous layer-sliced pipeline parallelism; hits MLX vs. SGLang quantization/config mismatches; no cross-engine KV-cache transfer, no speculative cross-engine drafting, no Vulkan/Arc/ANE, no token-parity enforcement. |
| [`exo-explore/exo`](https://github.com/exo-explore/exo) | P2P consumer cluster sharding large models across local machines (primarily MLX on Apple Silicon with TB5 RDMA; historical tinygrad/CUDA paths). | Mixing Metal + CUDA/Vulkan in one inference suffers from backend fragmentation, quantization-format mismatch, lack of cross-vendor collectives, and scheduling/dependency fragility; effective production path is homogeneous Mac MLX. |
| [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (RPC backend `libggml-rpc`) | Serializes GGML tensor ops over TCP to remote `rpc-server` workers running Metal, CUDA, Vulkan, or CPU. | Single-engine (`GGML`) only — cannot harness `oMLX`, `vLLM`+`Emmy`, `Strata`, or ANE; TCP-only (no 100GbE RoCE RDMA); high sync latency and no KV-cache migration. |
| [`Lizonghang/prima.cpp`](https://github.com/Lizonghang/prima.cpp) | `llama.cpp` derivative with Pipelined-Ring Parallelism and `Halda` scheduler for 30B–70B models on low-resource home clusters. | Locked to `llama.cpp`/GGUF; no cross-engine composition, no RoCE, no ANE. |
| [`b4rtaz/distributed-llama`](https://github.com/b4rtaz/distributed-llama) | Lightweight C++ distributed tensor-parallel runner across consumer CPUs/devices (`dllama worker`). | Single custom C++ engine (mostly CPU/simple kernels); not competitive with native Metal/CUDA/Vulkan engines and does not compose external backends. |
| [`trymirai/uzu`](https://github.com/trymirai/uzu) | Rust inference engine for Apple Silicon combining native Metal GPU kernels with Apple Neural Engine (via MPSGraph). | macOS-only single monolithic engine; no Linux, no Vulkan/CUDA/Arc, no meta-layer above other engines. |
| [`mechramc/Orion`](https://github.com/mechramc/Orion) | Direct Apple Neural Engine inference/training runtime bypassing CoreML via private `_ANEClient`/`_ANECompiler` + `IOSurface`. | macOS ANE-only; no GPU co-execution or cross-engine protocol. |
| [`jundot/omlx`](https://github.com/jundot/omlx) | High-throughput macOS MLX server with continuous batching and paged SSD prefix caching. | Apple Silicon MLX-only; no Linux Vulkan, no ANE, no cross-vendor KV/spec-decode bridge. |
| [`Niko1221/Strata`](https://github.com/Niko1221/Strata) | Consumer-hardware MoE local inference engine using tiered VRAM/RAM/storage expert caching across NVIDIA, AMD, Intel, Apple Silicon. | Standalone engine; does not compose with `oMLX`, `llama.cpp`, `vLLM`, or ANE inside one inference pass. |
| [`cloudrift-ai/emmy`](https://github.com/cloudrift-ai/emmy) | GPU compiler & autotuning kernel generator (plugs into `vLLM`) beating `cuBLASLt` on modern NVIDIA GPUs (RTX 50-series). | Kernel-level CUDA plugin for `vLLM`; not a heterogeneous multi-vendor composer. |

### 2.3 Cross-Engine KV Transport & Compiler/Kernel Frameworks

| Repository | What It Actually Does | Where It Stops |
|---|---|---|
| [`LMCache/LMCache`](https://github.com/LMCache/LMCache) | KV-cache extraction/sharing middleware for `vLLM`, `SGLang`, `TensorRT-LLM`. | Zero support for `MLX`/`oMLX`, `llama.cpp`, `Strata`, Vulkan, Metal, or ANE. |
| [`kvcache-ai/Mooncake`](https://github.com/kvcache-ai/Mooncake) | RDMA/NVLink/HIP/TCP Transfer Engine for disaggregated KV serving. | Raw byte-buffer transport for homogeneous CUDA/HIP engines; no cross-engine KV wire schema/translator. |
| [`ai-dynamo/nixl`](https://github.com/ai-dynamo/nixl) | NVIDIA Inference Xfer Library (UCX/RoCE, GDS, Libfabric, S3-RDMA, TCP) for point-to-point KV transfer. | NVIDIA-centric transport; no Metal/Vulkan/MLX/llama.cpp adapters or layout translators. |
| [`pytorch/executorch`](https://github.com/pytorch/executorch), [`microsoft/onnxruntime`](https://github.com/microsoft/onnxruntime), [`iree-org/iree`](https://github.com/iree-org/iree), [`mlc-ai/mlc-llm`](https://github.com/mlc-ai/mlc-llm) | Graph-level AOT compilation & static delegate/EP partitioning (CPU/GPU/NPU). | Require full model re-export/recompilation into one IR; static EP assignment; cannot dynamically compose pre-existing peak-tuned engines (`oMLX`, `llama.cpp`, `Emmy`/`vLLM`, `Strata`) or verify token-exact parity across live backends. |
| [`pytorch/helion`](https://github.com/pytorch/helion), [`tracel-ai/burn`](https://github.com/tracel-ai/burn) (`CubeCL`), [`huggingface/candle`](https://github.com/huggingface/candle) | Portable kernel DSLs / Rust tensor frameworks targeting multiple GPU backends (CUDA, Metal, Vulkan, ROCm, TPU). | Single-framework portability ("compile one kernel for target X"), NOT a meta-runtime that orchestrates multiple heterogeneous engines and silicon types in one execution. |

---

## 3. Novelty Map: Crowded vs. Wide-Open Technical Gaps

### What Is **NOT** Novel (Do Not Claim Breakthroughs Here)
1. **Same-SoC NPU+GPU co-execution in a single custom runtime:** Thoroughly explored by `HeteroLLM`/`HeteroInfer` (SOSP '25), `PowerInfer-2`, `llm.npu`, `Agent.xpu`, `BIDENT`, `NPUMoE`, `trymirai/uzu`, and `lemonade-sdk`.
2. **The abstract idea of NPU draft → GPU verify:** Published by Apple (`Mirror-SD`, arXiv:2510.13161), `SD-HC` (OpenReview), `sd.npu` (arXiv:2510.15312), and CPU/GPU `Dovetail` (arXiv:2412.15286).
3. **Homogeneous-engine distributed consumer inference:** Done by `llama.cpp` RPC, `Prima.cpp`, `exo`, and `distributed-llama`.
4. **Datacenter CUDA prefill/decode disaggregation:** Mature territory (`DistServe`, `Splitwise`, `Mooncake`, `LMCache`, `NIXL`, `HexGen-2`, `Helix`).
5. **Static local recipe launchers or HTTP model routers:** Crowded (`llama-swap`, `LocalAI`, `LiteLLM`, `omarchy-local-ai`, `0xSero` recipe-kit).

### Research gaps on heterogeneous local hardware
The test configuration combines **Apple Silicon (macOS Metal + Linux Asahi/Honeykrisp Vulkan + Linux/macOS Apple ANE) + Intel Arc B60 (Vulkan/SYCL) + NVIDIA CUDA/GB10 + AMD RDNA + 100GbE RoCE**. Four specific technical problems have **no credible prior art** on arXiv or GitHub:

1. **Cross-Engine, Cross-Vendor Lossless KV-Cache Wire Protocol & Layout/Quant Translator:** Nobody has built a canonical KV-cache interchange format and fast zero/low-copy layout + RoPE (`interleaved` vs. `split-half`) + quantization-block translator between **different local engines** (`vLLM`/`SGLang` FP16/BF16 paged KV ↔ `MLX`/`oMLX` `[B,H,S,D]` affine-quantized KV ↔ `llama.cpp` GGML Q8_0/F16 KV ↔ `Strata`).
2. **Engine-Agnostic Asymmetric Speculative Decoding Fabric (Intra-Mac Linux ANE+Vulkan AND 100GbE dGPU→Mac):**
   - *Zero open-source work* runs **Linux Apple ANE (`omarchy-ane`) drafting concurrently for Linux Honeykrisp/Vulkan GPU (`omarchy-mlx`) verification** (every prior ANE paper — `Orion`, `NPUMoE`, `Mirror-SD`, `uzu` — is macOS-only).
   - *Zero prior work* pairs a **fast, small-VRAM discrete GPU** (NVIDIA GB10/RTX with `vLLM`+`Emmy` or Intel Arc B60 / AMD RDNA) running a 1B–4B draft model over **100GbE** with a **high-unified-memory Apple Silicon Mac** (`oMLX` or `mlx-omarchy`) verifying a 70B–400B target model that cannot fit in dGPU VRAM — achieving **lossless exact target distribution** while transferring only **kilobytes of token IDs + top-k/full draft probabilities per step** (completely bypassing KV-cache format coupling!).
3. **Op/Stage-Level Heterogeneous Backend Routing with a Deterministic "Same Tokens First" Parity Gate:** Existing multi-backend tools (`ORT`, `ExecuTorch`, `Parallax`, `exo`) treat numerical drift between Metal, Vulkan, CUDA, and ANE as an afterthought. No meta-runtime enforces a **preflight deterministic parity contract** (greedy token-exact match + max logit L∞ / KL-divergence threshold across engines/quant schemes) before promoting a heterogeneous split or kernel route.
4. **Live Silicon-Probed, Benchmark-Receipt-Backed Composition Planner:** Replacing static YAML recipes (`omarchy-local-ai`, `0xSero`, `llama-swap`) with a live runtime profiler that measures actual host/fabric telemetry (HBM vs. UMA bandwidth, prefill TFLOPS, ANE dispatch latency, 100GbE RoCE RTT/BW) and synthesizes verified execution plans backed by reproducible benchmark receipts.

---

## 4. Top 3 Publishable Breakthrough Candidates

### Candidate 1: **SpecFabric — Engine-Agnostic Asymmetric Speculative Decoding over Local Silicon & 100GbE** *(Highest ROI, Lowest Friction, Immediate Measured Speedup)*
* **Core Mechanism:** A lightweight **Draft–Verify Wire Protocol** (token IDs + draft logprobs/top-k + rollback cursor; <64 KB/round over UNIX SHM or 100GbE TCP/RDMA) that sits *above* arbitrary unmodified or minimally patched local engines.
* **Two Flagship Lab Configurations:**
  1. **Intra-Mac Linux ANE + Honeykrisp/Vulkan:** `omarchy-ane` drafts 4–8 tokens on the Apple Neural Engine while `mlx-omarchy` (Vulkan/Honeykrisp) verifies a 14B–32B model on the Apple GPU in parallel — the **first open-source Linux ANE+GPU speculative co-execution**.
  2. **Inter-Node 100GbE Asymmetric Split (dGPU Draft → UMA Mac Verify):** An NVIDIA GB10/CUDA (`vLLM`+`Emmy`) or Intel Arc B60 / AMD RDNA (`llama.cpp` Vulkan) runs a 1B–3B draft at 300–600 tok/s and streams speculative trees over 100GbE to an Apple Silicon Mac (`oMLX`/`mlx-omarchy`) verifying a 70B–235B MoE model that exceeds dGPU VRAM.
* **Why It's a Breakthrough:** Completely sidesteps the cross-engine KV-cache incompatibility problem while delivering **provably lossless target-distribution parity** (standard Leviathan/Chen rejection sampling + greedy exact-match mode) across completely different vendors and engines.
* **Benchmark Target:** End-to-end tok/s, TTFT, acceptance rate ($\alpha$), wire RTT overhead (<0.2 ms on 100GbE), and 100% greedy token-exact parity vs. standalone target engine.

### Candidate 2: **XKV-Bridge — Canonical Cross-Engine KV-Cache Wire Protocol & RoCE Disaggregation (CUDA/Vulkan Prefill → MLX/Metal Decode)** *(Deepest Systems Paper)*
* **Core Mechanism:** Define a minimal **Canonical KV Tensor Descriptor + Streaming Translator** (`XKV`) over 100GbE RoCE/RDMA (leveraging `Mooncake Transfer Engine` or `UCX`/`ibverbs` on Linux + RDMA/TCP on macOS) that normalizes:
  - Tensor layout (`[layers, 2, heads, seq, dim]` vs. paged blocks),
  - RoPE convention (`interleaved` vs. `split-half` — or pre-RoPE canonicalization),
  - Quantization / dtype parity (`BF16`/`FP16` exact wire transfer, or calibrated `Q8_0` ↔ MLX affine-8).
* **Flagship Lab Configuration:** Compute-dense discrete GPU (**NVIDIA GB10/CUDA** running `vLLM`+`Emmy`, or **Intel Arc B60 / AMD RDNA** Vulkan) executes long-context prefill (16K–128K tokens, 5×–15× faster prompt ingestion than Mac GPU), streams translated KV pages over 100GbE RoCE to a high-memory **Apple Silicon Mac** (`oMLX` or `mlx-omarchy`) for memory-bandwidth-efficient decode (and/or `oMLX` SSD prefix cache).
* **Why It's a Breakthrough:** First open-source system to perform **cross-engine, cross-vendor prefill-decode disaggregation** (`CUDA/Vulkan → Metal/MLX`), closing the exact gap left by `LMCache`, `Mooncake`, `NIXL`, and `Parallax`.
* **Benchmark Target:** Long-context TTFT speedup (16K–64K prompts), KV translation + 100GbE transfer overhead vs. Mac-local prefill time, and exact/near-exact logit divergence (`KL < 1e-4`, greedy parity rate) on `oMLX` and `mlx-omarchy`.

### Candidate 3: **SiliconComposer — Hardware-Probed, Parity-Gated Meta-Runtime Above Local Engines** *(Unifying Architecture & Tooling Moat)*
* **Core Mechanism:** A meta-runtime daemon sitting above `oMLX`, `mlx-omarchy`, `llama.cpp`, `vLLM`+`Emmy`, `Strata`, and `omarchy-ane` with three stages:
  1. **Live Silicon & Fabric Probe:** Runs a 2-second micro-benchmark suite on startup/topology change to measure real per-device memory bandwidth, GEMM TFLOPS, ANE dispatch latency, and inter-node 100GbE RTT/throughput (no stale static YAML assumptions).
  2. **Stage/Op Composition Planner:** Automatically chooses among single-engine execution, `SpecFabric` cross-engine speculation (Candidate 1), or `XKV-Bridge` disaggregated prefill/decode (Candidate 2) based on prompt length, model size vs. VRAM/UMA, and measured roofline crossover points.
  3. **"Same Tokens First" Parity Gate:** Before activating any heterogeneous split or backend kernel substitution (e.g., `Emmy` kernel, Vulkan vs. Metal, ANE draft), runs a deterministic prompt verification suite recording exact token parity / max logit error and writes an immutable benchmark receipt.
* **Why It's a Breakthrough:** Elevates local AI orchestration from static HTTP proxies (`llama-swap`, `LocalAI`) and hand-tuned recipes (`0xSero`, `omarchy-local-ai`) into a **self-verifying, multi-engine heterogeneous execution fabric**.

---

## 5. Verification Ledger (All Citations Verified via Live Web Search)

- **arXiv papers verified (34):** `2612.16206` (CoRE + APP, Chaofan Ling et al., SRIBD/Huawei — coordinated global KV residency & adaptive prefix eviction for agentic LLM serving on vLLM+Mooncake, -38%/-52% mean TTFT; archived on CT 353 mp6 + QNAP), `2610.29873` (HAWK), `2611.06513` (HELIX), `2608.03893` (Closed-Form Cross-Model KV), `2607.28979` (MoT KV), `2607.00501` (BaseRT), `2606.22283` (Apple ANE Arch/Perf), `2606.05271` (BIDENT), `2604.18788` (NPUMoE), `2603.06728` (Orion), `2512.17910` (aLoRA), `2510.15312` (sd.npu), `2510.13161` (Mirror-SD), `2510.09665` (LMCache), `2509.26182` (Parallax), `2506.24045` (Agent.xpu), `2505.13254` (HeteroSpec), `2504.15303` (Heterogeneous Clusters), `2504.08791` (Prima.cpp), `2502.07903` (HexGen-2), `2501.14794` (HeteroLLM/HeteroInfer), `2412.15286` (Dovetail), `2407.11798` (PipeInfer), `2407.05858` (llm.npu), `2407.00079` (Mooncake), `2406.06282` (PowerInfer-2), `2406.02532` (SpecExec), `2406.01566` (Helix), `2405.01814` (Lamina), `2404.14527` (Mélange), `2401.09670` (DistServe), `2311.18677` (Splitwise), `2311.11514` (HexGen), `2209.01188` (Petals); plus OpenReview `SD-HC`.
- **GitHub repositories verified (27):** `exo-explore/exo`, `GradientHQ/parallax`, `ggml-org/llama.cpp`, `Lizonghang/prima.cpp`, `b4rtaz/distributed-llama`, `trymirai/uzu`, `mechramc/Orion`, `lemonade-sdk/lemonade`, `mostlygeek/llama-swap`, `mudler/LocalAI`, `ollama/ollama`, `BerriAI/litellm`, `vllm-project/semantic-router`, `sybil-solutions/local-ai-recipe-kit`, `sybil-solutions/inference-optimisation-skill`, `omacom/omarchy-local-ai`, `LMCache/LMCache`, `kvcache-ai/Mooncake`, `ai-dynamo/nixl`, `pytorch/executorch`, `iree-org/iree`, `microsoft/onnxruntime`, `mlc-ai/mlc-llm`, `pytorch/helion`, `tracel-ai/burn`, `huggingface/candle`, `cloudrift-ai/emmy`, `Niko1221/Strata`, `jundot/omlx`.

### Addendum (2026-12-14): Cross-Link — CoRE + APP (`arXiv:2612.16206`)
- **Paper:** Chaofan Ling, Xuebing Yu, Yingquan Wang, Entong Li, Shihao Zhang, Lina Lu, Rongzhao Zhang, Shiliang Fan, Cong Pan, Xianggen Cheng, Li Zeng (*SRIBD & Huawei Technologies*), *"Coordinated KV Cache Residency and Adaptive Prefix Eviction for Agentic LLM Serving"*, [arXiv:2612.16206](https://arxiv.org/abs/2612.16206) (2026).
- **Relevance to NeuralSplice / XKV-Bridge:** Formulates multi-instance tiered KV caching (DP accelerator tiers + shared host memory via vLLM + Mooncake) as maximizing reachable prefix reuse under a global memory budget. **CoRE** tracks each KV block as a single globally shared logical object and reclaims duplicate tier copies first (-38% mean TTFT with host tier, -52% without); **APP** evicts context-rewritten unusable suffixes first and switches online across three return-time models (+6.4 pts contiguous-prefix hit rate over LRU, -34% TTFT standalone). Directly informs XKV-Bridge's cross-node KV deduplication and prefix-eviction policy across heterogeneous Mac/GPU pools.
- **Permanent archive:** CT 353 ZFS `mp6` (`/opt/archive-5tb/model-archive/papers/arxiv-2612.16206/`) & QNAP (`/opt/archive-qnap/model-archive/papers/arxiv-2612.16206/`); PDF `sha256:b871094ba702a1b5ed659664fed8767785db3dea596e4bccc8577152fa4dc57d`.
