# Recipe: 8 GB VRAM (RTX 4070 class, Windows or Linux)

How I serve a model through NeuralSplice on a consumer card like the
RTX 4070's 8 GB: the right engine, a drafter that costs zero VRAM, and
host RAM doing the memory work the card cannot.

The @NotisNetwork catch that prompted this: on that box the recommender
used to rank vLLM #1 with a "~2x faster" install hint. That number is
batched-serving throughput, and it needs a model plus concurrent KV
sharing the card. Eight GB does not have that headroom, and on Windows
vLLM cannot even install (upstream ships Linux wheels; WSL2 is a Linux
guest, not the host). `splice engines recommend` now checks
`dedicated_memory_bytes` and the OS, so this host gets llama.cpp or
Ollama ranked first instead.

## 1. Engine: llama.cpp or Ollama

Pick a GGUF whose Q4_K_M weights fit the card with KV room to spare:
a 7-8B model is comfortable at ~5-6 GB, a 13B is the ceiling.

```sh
# Linux or Windows installer path
llama-server -m Qwen3-8B-Q4_K_M.gguf --port 8080 -ngl 99

# or the packaged path
ollama pull qwen3:8b && ollama serve   # :11434
```

`splice discover` finds either one on its port; `splice engines install
llamacpp` (or `ollama`) walks the same path.

## 2. Drafting with zero VRAM: the history-lookup arm

There is no VRAM left for a draft model, so do not give it one. `splice
up MODEL.gguf` with no `--draft-spec`/`--draft-model` lets the
metacontroller run its ngram/history-lookup draft arm: it speculates
from the session's own token history entirely on the host side, costs
the card nothing, and the controller only keeps it while acceptance
beats plain decode (`spec.offered`/`accepted` in `/v1/splice/stats` is
the honest signal). When a prompt repeats earlier context (code edit
loops, retries, templated requests) lookup wins real tokens; when it
does not, the metacontroller falls back to monolith decode on its own.

```sh
splice up /models/Qwen3-8B-Q4_K_M.gguf        # managed door on :18092
splice doctor
curl -s http://127.0.0.1:18092/v1/splice/stats | jq .spec
```

Passing a `--draft-model` GGUF here is possible but wrong on an 8 GB
card: the draft weights steal exactly the KV room the target needs.

## 3. Host-RAM conversation parking

Conversation roots the engine drops still cost a cold re-admit when the
session returns. Parking their accounting in host RAM (which this box
has plenty of, even when VRAM is full) makes a returning session
recover its routing context instead of starting cold:

```sh
splice serve route.json --conversation-cache-mib 256
```

`route` takes the same flag, and `conversation_cache_mib` in the route
file pins it. Entries are accounting only (session, digest, parked root
ids, owning engine), a few bytes plus 4 B/token; a hit restores the
lease, a miss costs one lookup. `convcache` metrics report
`hit_rate`: None until the first lookup, never a fabricated number.

## What does not apply here

The Neural Conductor's ANE offload arm is Apple Silicon only. There is
no Neural Engine on this box, and nothing in this recipe needs one:
the lookup drafter is generic CPU work and the parking cache is plain
host RAM. If I later run this fleet through a Mac front host, the
conductor can still advise the decode; it just cannot borrow an ANE
that is not there.

Likewise: vLLM and SGLang stay Linux-serving engines for bigger cards
(`splice engines recommend` ranks them again from 16 GB up, where the
batched-serving gain is real). On this box they are correctly absent
from the list.
