from pathlib import Path
import numpy as np
from . import trajectories as t
from .model import TemporalBlock

def train_temporal(root: Path) -> TemporalBlock:
    """Train the motif continuation auxiliary task and MoE/route heads on CPU."""
    import torch
    from torch import nn

    torch.set_num_threads(6)
    torch.manual_seed(791)
    rng = np.random.default_rng(791)
    train, _ = t.build_dataset(root, 24, 0)
    _, aux, _, _, moe, route, _, veto = t.extract_windows(train, include_veto=True)
    frames = []
    for q in train:
        x = np.pad(q.features, ((63, 0), (0, 0)))
        frames.append(np.lib.stride_tricks.sliding_window_view(x, 64, axis=0).swapaxes(1, 2)[:q.reactive_step])
    windows = np.concatenate(frames)
    live = windows[np.any(windows != 0, axis=-1)]
    mu, sd = live.mean(0), live.std(0).clip(.01)
    z = ((windows - mu) / sd).clip(-3, 3)
    z[~np.any(windows, axis=-1)] = 0
    # Pair ordinary suffixes with partial third copies of motifs of different lengths.
    # The two feature channels are suffix length (capped at 8), and completed periods beyond the first.
    prior = []
    for q in train:
        prior.extend(q.prefix[:q.reactive_step])
    n = len(windows)
    assert len(prior) == n == len(aux)
    period = rng.integers(2, 9, n)
    repeat = rng.integers(0, 2 * period, n)
    positive = repeat > period
    # For ordinary prefixes preserve the actual observed suffix/miss distribution.
    ordinary = rng.random(n) < .5
    repeat[ordinary] = np.asarray(prior)[ordinary, 1]
    positive[ordinary] = False
    fraction = np.where(ordinary, 0, repeat / period)
    context = np.column_stack((np.asarray(prior)[:, 0] / 8, repeat.clip(0, 8) / 8, fraction, aux))
    x = torch.tensor(z)
    state = torch.tensor(context, dtype=torch.float32)
    y = torch.tensor(positive, dtype=torch.float32)
    k, route = torch.tensor(moe), torch.tensor(route)
    veto_t = torch.tensor(veto, dtype=torch.float32)
    projection = nn.Linear(1024, 1024, bias=False)
    readout = nn.Linear(4096, 7)
    veto_head = nn.Linear(4096, 1)  # causal cost veto: does this step's action lose
    opt = torch.optim.AdamW([*projection.parameters(), *readout.parameters(), *veto_head.parameters()], lr=.00045)
    ce = nn.CrossEntropyLoss(ignore_index=-1)
    bce = nn.BCEWithLogitsLoss()
    for _ in range(6):
        for idx in torch.randperm(n).split(96):
            a, b = x[idx, :, None, :], x[idx, None, :, :]
            pairs = torch.cat([(a - b).abs(), a * b], -1).reshape(len(idx), 64, 1024)
            pairs[:, :, :8] = x[idx]
            pairs[:, :, 8:15] = state[idx, None, :] * 4
            h = projection(pairs).relu()
            pooled = torch.cat([h[:, -1], h[:, -8:].mean(1), h.mean(1), h.amax(1)], 1)
            o = readout(pooled)
            v = veto_head(pooled).squeeze(-1)
            labeled = veto_t[idx] >= 0
            veto_loss = bce(v[labeled], veto_t[idx][labeled]) if labeled.any() else v.sum() * 0.0
            loss = 2 * bce(o[:, 0], y[idx]) + ce(o[:, 1:4], k[idx]) + ce(o[:, 4:], route[idx]) + veto_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
    return TemporalBlock(mu, sd, projection.weight.detach().half().numpy(),
                         readout.weight.detach().numpy(), readout.bias.detach().numpy(),
                         veto_weight=veto_head.weight.detach().numpy(),
                         veto_bias=veto_head.bias.detach().numpy())
