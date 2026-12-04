# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Batched multi-start gradient ascent for argmax_a Q(s, a).

The original implementation looped in Python over every state in the batch
and over every start point, doing one forward/backward pass of batch size 1
per iteration (up to ``B * starts * iters`` passes per training step). Here
all ``B * starts`` candidates are optimised together in a single tensor,
so each iteration is one forward/backward pass regardless of batch size.
Gradients are taken with ``torch.autograd.grad`` w.r.t. the action only, so
nothing accumulates in the network's ``.grad`` buffers.
"""
from __future__ import annotations

import numpy as np
import torch


def ga_argmax_action(qnet, states, a_bounds=(-1.0, 1.0), iters: int = 40, lr: float = 1e-2,
                     tol: float = 1e-6, device='cpu', warmstart=None, tau_dynamic=None,
                     rng: np.random.Generator | None = None):
    """
    Find ``a* = argmax_a Q(s, a)`` for one state ``(S,)`` or a batch ``(B, S)``.

    ``qnet`` maps ``(B, S), (B, 1) -> (B,)``. Each state is optimised from
    three starts: ``warmstart`` (scalar or ``(B,)``, default interval
    midpoint), one point in the lower third (10-40 %) and one in the upper
    third (60-90 %) of ``a_bounds``. Each start runs at most ``iters`` steps
    of size ``lr`` and stops when |dQ| < ``tol`` (or ``tau_dynamic`` if
    given). Returns a ``float`` for a single state, else a ``(B,)`` array.
    """
    rng = rng or np.random.default_rng()
    single = np.ndim(states) == 1
    s = torch.as_tensor(np.asarray(states, np.float32) if not torch.is_tensor(states) else states,
                        dtype=torch.float32, device=device)
    if s.dim() == 1:
        s = s.unsqueeze(0)
    B = s.shape[0]
    a_min, a_max = float(a_bounds[0]), float(a_bounds[1])
    if tau_dynamic is not None:
        tol = tau_dynamic

    if warmstart is None:
        warm = np.full(B, 0.5 * (a_min + a_max))
    else:
        warm = np.broadcast_to(np.asarray(warmstart, np.float64).reshape(-1), (B,))
    lo = a_min + rng.uniform(0.1, 0.4, B) * (a_max - a_min)
    hi = a_min + rng.uniform(0.6, 0.9, B) * (a_max - a_min)
    starts = np.stack([warm, lo, hi], axis=1)                          # (B, K)
    K = starts.shape[1]

    s_rep = s.repeat_interleave(K, dim=0)                              # (B*K, S)
    a = torch.tensor(starts.reshape(-1, 1), dtype=torch.float32, device=device)
    active = torch.ones(B * K, dtype=torch.bool, device=device)
    prev_q = None

    for _ in range(iters):
        a.requires_grad_(True)
        q = qnet(s_rep, a)
        (g,) = torch.autograd.grad(q.sum(), a)
        with torch.no_grad():
            a = (a + lr * g * active.unsqueeze(1)).clamp_(a_min, a_max)
            q_d = q.detach()
            if prev_q is not None:
                active &= (q_d - prev_q).abs() >= tol
                if not bool(active.any()):
                    break
            prev_q = q_d

    with torch.no_grad():
        q_final = qnet(s_rep, a).view(B, K)
        best = q_final.argmax(dim=1)
        a_best = a.view(B, K).gather(1, best.unsqueeze(1)).squeeze(1).cpu().numpy()
    return float(a_best[0]) if single else a_best
