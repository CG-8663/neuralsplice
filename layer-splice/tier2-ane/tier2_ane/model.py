"""Neural Conductor: a 16-step collapse head plus the v2 64-step temporal block.

Architecture designed natively for Apple Silicon ANE H13/H14 (`mil-hwxc`):
  - Input x[1, 256]:
      [0..127]  : normalized sliding window W=16 x 8 MetaFeatures
      [128..191]: causal 1-step temporal finite differences (last 8 steps x 8)
      [192..223]: recent-4 vs earlier-12 mean & volatility contrast (32 dims)
      [224..250]: aux context (vram_pressure, kv_occupancy, prompt_norm, hw_flags)
                  + second-order entropy/margin curvature terms
      [251..254]: zero reserved
      [255]     : 1.0 homogeneous bias coordinate (preserved through ReLU layers!)
  - Layer 1: h1 = relu(x @ W1^T)      [compiled as 1 H13 composed-chain ANEC]
  - Layer 2: h2 = relu(h1 @ W2^T)     [compiled as 1 H13 composed-chain ANEC]
  - Head:    y  = h2 @ W3^T           [compiled as 1 H13 matmul ANEC]
  - Outputs y[0..7]:
      y[0]    : spiral_logit_h8       (sigmoid -> proactive_spiral_prob @ <=10 tok)
      y[1]    : spiral_logit_h16      (sigmoid -> proactive_spiral_prob @ <=18 tok)
      y[2..4] : moe_k_logits[3]       (classes: k=4, k=8, k=16)
      y[5..7] : route_logits[3]       (classes: keep, xkv_prefill, dual_quant)
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

INPUT_DIM = 256
HIDDEN_DIM = 256
OUT_LOGITS = 8


def fp16_round(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float32)


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -20.0, 20.0)
    return 1.0 / (1.0 + np.exp(-z))


def softmax(z: np.ndarray, axis: int = -1) -> np.ndarray:
    zm = z - np.max(z, axis=axis, keepdims=True)
    e = np.exp(np.clip(zm, -20.0, 20.0))
    return e / np.sum(e, axis=axis, keepdims=True)


def featurize_batch(
    windows: np.ndarray,
    aux_meta: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
) -> np.ndarray:
    """Convert (N, 16, 8) windows + (N, 4) meta into (N, 256) fp16-safe input vectors."""
    N = windows.shape[0]
    norm_w = (windows - mean[None, None, :]) / std[None, None, :]
    norm_w = np.clip(norm_w, -8.0, 8.0)
    norm_w[np.all(windows == 0, axis=2)] = 0

    X = np.zeros((N, INPUT_DIM), dtype=np.float32)
    # 0..127: full 16x8 normalized temporal trajectory
    X[:, 0:128] = norm_w.reshape(N, 128)
    # 128..191: causal finite differences over most recent 8 intervals
    diffs = norm_w[:, 8:16, :] - norm_w[:, 7:15, :]
    X[:, 128:192] = np.clip(diffs.reshape(N, 64), -8.0, 8.0)

    # 192..223: multi-horizon statistics (last4 mean, first12 mean, last4-first12 shift, last4 std)
    m_recent = norm_w[:, 12:16, :].mean(axis=1)
    m_early = norm_w[:, 0:12, :].mean(axis=1)
    s_recent = norm_w[:, 12:16, :].std(axis=1)
    X[:, 192:200] = m_recent
    X[:, 200:208] = m_early
    X[:, 208:216] = np.clip(m_recent - m_early, -8.0, 8.0)
    X[:, 216:224] = np.clip(s_recent, 0.0, 8.0)

    # 224..227: hardware/context metadata (vram, kv_occ, prompt_norm, hw_flags)
    X[:, 224:228] = np.clip(aux_meta, -4.0, 4.0)

    # 228..235: second-order curvature on last 4 steps (accel of margin/entropy/accept/parity)
    d1 = norm_w[:, 15, :] - norm_w[:, 13, :]
    d2 = norm_w[:, 13, :] - norm_w[:, 11, :]
    X[:, 228:236] = np.clip(d1 - d2, -8.0, 8.0)

    # 236..243: cumulative min/max indicators over window for entropy & margin
    X[:, 236:244] = np.clip(norm_w.min(axis=1), -8.0, 8.0)
    X[:, 244:252] = np.clip(norm_w.max(axis=1), -8.0, 8.0)

    # 255: homogeneous bias coordinate (kept at 1.0 through hidden ReLU layers)
    X[:, 255] = 1.0
    return fp16_round(X)


class TemporalContext:
    """Accumulate 64 frames from overlapping 16-frame publications, never across requests."""

    def __init__(self) -> None:
        self.frames = np.zeros((64, 8), dtype=np.float32)
        self.last_step = 0

    def update(self, window: np.ndarray, step: int, valid: int) -> None:
        gap = step - self.last_step
        self.last_step = step
        if not 0 < gap < valid <= len(window):
            self.frames.fill(0)
        else:
            self.frames[:-gap] = self.frames[gap:]
        if 0 < valid <= len(window):
            self.frames[-valid:] = window[-valid:]


@dataclass
class TemporalBlock:
    mu: np.ndarray
    sd: np.ndarray
    projection: np.ndarray
    readout: np.ndarray
    bias: np.ndarray
    veto_weight: np.ndarray | None = None  # (1,4096) causal cost-veto head
    veto_bias: np.ndarray | None = None    # (1,)

    def encode(self, frames, aux, misses, recurrence, progress):
        z = ((frames - self.mu) / self.sd).clip(-3, 3)
        z[~frames.any(axis=1)] = 0
        a, b = z[:, None, :], z[None, :, :]
        pairs = np.concatenate([np.abs(a - b), a * b], axis=-1).reshape(64, 1024)
        pairs[:, :8] = z
        pairs[:, 8:11] = (misses / 2, recurrence / 2, progress * 4)
        pairs[:, 11:15] = aux * 4
        return pairs

    def decode(self, h, short):
        pooled = np.concatenate((h[-1], h[-8:].mean(0), h.mean(0), h.max(0)))
        scores = self.readout @ pooled + self.bias
        # Short collapse risk and sustained periodicity are distinct hazards.
        short[0] = max(short[0], scores[0])
        short[2:] = scores[1:]
        return short

    def veto_logit(self, h) -> float | None:
        """Causal cost-veto logit from the pooled window embedding; None when the
        loaded package predates the veto head (untrained -> never veto)."""
        if self.veto_weight is None or self.veto_bias is None:
            return None
        pooled = np.concatenate((h[-1], h[-8:].mean(0), h.mean(0), h.max(0)))
        return float((self.veto_weight @ pooled)[0] + self.veto_bias[0])


@dataclass
class TemporalNeuralController:
    W1: np.ndarray  # (256, 256) float32
    W2: np.ndarray  # (256, 256) float32
    W3: np.ndarray  # (256, 256) float32 (active rows 0..7)
    feat_mean: np.ndarray  # (8,) float32
    feat_std: np.ndarray  # (8,) float32
    temporal: TemporalBlock | None = None

    def enforce_invariants(self) -> None:
        # Preserve x[255]=1.0 -> h1[255]=1.0 -> h2[255]=1.0 through ReLU layers
        self.W1[255, :] = 0.0
        self.W1[255, 255] = 1.0
        self.W2[255, :] = 0.0
        self.W2[255, 255] = 1.0
        self.W3[OUT_LOGITS:, :] = 0.0

    def forward_raw(self, X: np.ndarray, quantize_fp16: bool = False) -> tuple[np.ndarray, dict[str, np.ndarray]]:
        if quantize_fp16:
            X = fp16_round(X)
            W1, W2, W3 = fp16_round(self.W1), fp16_round(self.W2), fp16_round(self.W3)
        else:
            W1, W2, W3 = self.W1, self.W2, self.W3

        z1 = X @ W1.T
        h1 = np.maximum(z1, 0.0)
        if quantize_fp16:
            h1 = fp16_round(h1)

        z2 = h1 @ W2.T
        h2 = np.maximum(z2, 0.0)
        if quantize_fp16:
            h2 = fp16_round(h2)

        y = h2 @ W3.T
        if quantize_fp16:
            y = fp16_round(y)

        return y[:, :OUT_LOGITS], {"X": X, "h1": h1, "h2": h2, "z1": z1, "z2": z2}

    def predict(self, windows: np.ndarray, aux_meta: np.ndarray, quantize_fp16: bool = False) -> dict[str, np.ndarray]:
        X = featurize_batch(windows, aux_meta, self.feat_mean, self.feat_std)
        logits, _ = self.forward_raw(X, quantize_fp16=quantize_fp16)
        return {
            "logits": logits,
            "spiral_prob_h8": sigmoid(logits[:, 0]),
            "spiral_prob_h16": sigmoid(logits[:, 1]),
            "moe_k_probs": softmax(logits[:, 2:5], axis=1),
            "route_probs": softmax(logits[:, 5:8], axis=1),
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            p,
            W1=self.W1.astype(np.float32),
            W2=self.W2.astype(np.float32),
            W3=self.W3.astype(np.float32),
            feat_mean=self.feat_mean.astype(np.float32),
            feat_std=self.feat_std.astype(np.float32),
            **(vars(self.temporal) if self.temporal else {}),
        )

    @classmethod
    def load(cls, path: str | Path) -> TemporalNeuralController:
        with np.load(path) as d:
            model = cls(*(d[key].astype(np.float32) for key in ("W1", "W2", "W3", "feat_mean", "feat_std")))
            if "projection" in d:
                # Optional keys (veto head) are absent in pre-veto packages; load
                # only what exists so the veto head stays untrained -> never fires.
                model.temporal = TemporalBlock(**{
                    key: d[key].astype(np.float32)
                    for key in TemporalBlock.__annotations__ if key in d
                })
        model.enforce_invariants()
        return model


def train_controller(
    windows: np.ndarray,
    aux_meta: np.ndarray,
    y_h8: np.ndarray,
    y_h16: np.ndarray,
    y_moe: np.ndarray,
    y_route: np.ndarray,
    sample_weights: np.ndarray,
    *,
    epochs: int = 90,
    batch_size: int = 256,
    lr: float = 3e-3,
    weight_decay: float = 2e-3,
    seed: int = 7,
) -> tuple[TemporalNeuralController, list[dict[str, float]]]:
    """Train 3-layer TemporalNeuralController with AdamW and straight-through fp16 QAT."""
    rng = np.random.default_rng(seed)
    flat_w = windows.reshape(-1, windows.shape[-1])
    mean = flat_w.mean(axis=0).astype(np.float32)
    std = np.maximum(flat_w.std(axis=0).astype(np.float32), 1e-3)

    X_all = featurize_batch(windows, aux_meta, mean, std)
    N = X_all.shape[0]

    # Xavier / He init scaled conservatively for fp16 numerical stability
    W1 = (rng.normal(0, np.sqrt(2.0 / INPUT_DIM), (HIDDEN_DIM, INPUT_DIM)) * 0.75).astype(np.float32)
    W2 = (rng.normal(0, np.sqrt(2.0 / HIDDEN_DIM), (HIDDEN_DIM, HIDDEN_DIM)) * 0.75).astype(np.float32)
    W3 = (rng.normal(0, 0.05, (HIDDEN_DIM, HIDDEN_DIM))).astype(np.float32)
    W1[:, 255] = 0.0
    W2[:, 255] = 0.0
    W3[:, 255] = 0.0

    model = TemporalNeuralController(W1=W1, W2=W2, W3=W3, feat_mean=mean, feat_std=std)
    model.enforce_invariants()

    # AdamW state
    params = [model.W1, model.W2, model.W3]
    m_buf = [np.zeros_like(p) for p in params]
    v_buf = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step_t = 0
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        perm = rng.permutation(N)
        epoch_loss = 0.0
        n_batches = 0
        cos_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + np.cos(np.pi * epoch / max(1, epochs))))

        for start in range(0, N, batch_size):
            idx = perm[start : start + batch_size]
            B = len(idx)
            Xb = X_all[idx]
            yh8_b = y_h8[idx]
            yh16_b = y_h16[idx]
            ymoe_b = y_moe[idx]
            yroute_b = y_route[idx]
            wb = sample_weights[idx]

            # Straight-through fp16 QAT forward
            logits, cache = model.forward_raw(Xb, quantize_fp16=True)

            # 1. Spiral h8 weighted BCE
            p8 = sigmoid(logits[:, 0])
            loss_h8 = -np.mean(wb * (yh8_b * np.log(p8 + 1e-7) + (1.0 - yh8_b) * np.log(1.0 - p8 + 1e-7)))
            d_log8 = wb * (p8 - yh8_b) / B

            # 2. Spiral h16 weighted BCE
            p16 = sigmoid(logits[:, 1])
            loss_h16 = -np.mean(wb * (yh16_b * np.log(p16 + 1e-7) + (1.0 - yh16_b) * np.log(1.0 - p16 + 1e-7)))
            d_log16 = wb * (p16 - yh16_b) / B

            # 3. MoE k cross-entropy (with class balancing for k=4 / k=16)
            pmoe = softmax(logits[:, 2:5], axis=1)
            # Dense captures have no expert or phase labels (-1), not class 2.
            ymoe_oh = (ymoe_b[:, None] == np.arange(3)).astype(np.float32)
            loss_moe = -np.mean(np.sum(ymoe_oh * np.log(pmoe + 1e-7), axis=1))
            d_moe = (pmoe - ymoe_oh) * (ymoe_b[:, None] >= 0) / B

            # 4. Phase route cross-entropy
            proute = softmax(logits[:, 5:8], axis=1)
            yroute_oh = (yroute_b[:, None] == np.arange(3)).astype(np.float32)
            loss_route = -np.mean(np.sum(yroute_oh * np.log(proute + 1e-7), axis=1))
            d_route = (proute - yroute_oh) * (yroute_b[:, None] >= 0) / B

            # Small logit L2 keeps weights & logits well within high-precision fp16 range
            logit_reg = 2e-4
            loss = float(loss_h8 + loss_h16 + 0.9 * loss_moe + 0.9 * loss_route + 0.5 * logit_reg * np.mean(logits * logits))
            epoch_loss += loss
            n_batches += 1

            # Backward
            d_out = np.zeros((B, HIDDEN_DIM), dtype=np.float32)
            d_out[:, 0] = d_log8 + logit_reg * logits[:, 0] / B
            d_out[:, 1] = d_log16 + logit_reg * logits[:, 1] / B
            d_out[:, 2:5] = 0.9 * d_moe + logit_reg * logits[:, 2:5] / B
            d_out[:, 5:8] = 0.9 * d_route + logit_reg * logits[:, 5:8] / B

            h2 = cache["h2"]
            h1 = cache["h1"]
            Xc = cache["X"]

            gW3 = d_out.T @ h2
            dh2 = d_out @ model.W3
            dh2[h2 <= 0.0] = 0.0
            dh2[:, 255] = 0.0

            gW2 = dh2.T @ h1
            dh1 = dh2 @ model.W2
            dh1[h1 <= 0.0] = 0.0
            dh1[:, 255] = 0.0

            gW1 = dh1.T @ Xc

            # Mask frozen structural invariants
            gW1[255, :] = 0.0
            gW2[255, :] = 0.0
            gW3[OUT_LOGITS:, :] = 0.0

            step_t += 1
            for p_arr, grad, mb, vb in zip(params, [gW1, gW2, gW3], m_buf, v_buf):
                mb[:] = beta1 * mb + (1.0 - beta1) * grad
                vb[:] = beta2 * vb + (1.0 - beta2) * (grad * grad)
                m_hat = mb / (1.0 - beta1**step_t)
                v_hat = vb / (1.0 - beta2**step_t)
                p_arr[:] -= cos_lr * (m_hat / (np.sqrt(v_hat) + eps) + weight_decay * p_arr)

            model.enforce_invariants()

        if epoch % 20 == 0 or epoch == epochs - 1:
            history.append({"epoch": float(epoch), "loss": epoch_loss / max(1, n_batches)})

    # Snap weights to exact representable fp16 values so CPU reference and ANE fp16 match closely
    model.W1 = fp16_round(model.W1)
    model.W2 = fp16_round(model.W2)
    model.W3 = fp16_round(model.W3)
    model.enforce_invariants()
    return model, history
