
## 22:32 CST incident close + C-arm final gate
- Spark self-recovered 22:28 CST (load 121 to 9, ~2.5h; no hands needed — withdraw the physical-eyes ask).
- Wedge root cause: agent's 37 GB g32 smoke ran while josh-voice production (26.4 GB) + A-sweep server (28.6 GB) held VRAM — 63 GB demanded of 48 GB. Lesson: gate any spark load on nvidia-smi free-VRAM check before launch.
- Live C-arm definitively blocked by production residency: 48 − 28 ≈ 20 GB free; smallest cell model is 28.6 GB. Projected C (measured halves + receipted transfer, commit 0087fcf) stands as the C result.
- Final matrix: A-arms ×3 (27B-hybrid full, 32B 8K-32K + 64K cap-refused, Qwen4 full), B-Qwen4 Metal, BP-27B MLX — all banked and pushed.

## 01:10 CST B-27B Metal receipt (the last 27B cell)
- Live Metal standalone on the byte-identical QNAP GGUF (28,595,758,368 B, /Volumes/shared-nas/agent/qwen38-27b-stage0-q8_0.gguf), server :8295, 3 reps per length, median wall: 8K 86.7 s / 16K 132.0 s / 32K 241.2 s (64K measured-infeasible: single leg >30 min).
- vs A (Spark CUDA medians 55.6/82.0/101.3 s): Metal loses 1.6x / 1.6x / 2.4x - the 27B hybrid degrades on Metal with context exactly like Qwen4 (2.9x-4.3x pattern).
- Incident note: lease file was clobbered twice by my unverified-write path (00:35 blind write hit agent's live lease; 01:03 restore used Main's mis-relayed lane name 'agent'). Both corrected; lease-acquire-safe.sh (read-verify-then-write) replaces every grab path.
