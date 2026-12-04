# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""Off-policy CAQL trainer (critic + optional imitation actor)."""
from __future__ import annotations

import threading

from ra_avs.baselines.v1.optimizer import ga_argmax_action
import torch
import torch.nn.functional as F


class Trainer:
    """
    One gradient step = sample batch -> GA targets -> critic -> actor -> sync live copies.

    Thread model: only the training thread calls :meth:`train_step`; the
    control thread reads the *live* copies under ``live_lock``. ``train_lock``
    guards the learning networks against concurrent checkpointing.
    """

    def __init__(self, cfg, replay, qnet, qnet_live, q_target, q_opt, device,
                 actor=None, actor_live=None, actor_opt=None, logger=None):
        self.cfg = cfg
        self.replay = replay
        self.qnet, self.qnet_live, self.q_target = qnet, qnet_live, q_target
        self.q_opt = q_opt
        self.actor, self.actor_live, self.actor_opt = actor, actor_live, actor_opt
        self.device = device
        self.log = logger
        self.train_lock = threading.Lock()
        self.live_lock = threading.Lock()
        self.step_count = 0
        self.last_loss = (None, None)

    # ------------------------------------------------------------------
    def tick(self) -> None:
        """Run the periodic training work for the background thread."""
        if len(self.replay) < max(self.cfg.min_replay_size, self.cfg.batch_size):
            if self.log:
                self.log.info(f'Replay buffer {len(self.replay)}/{self.cfg.min_replay_size}')
            return
        for _ in range(self.cfg.updates_per_tick):
            q_loss, a_loss = self.train_step()
        if self.log:
            a_txt = f'{a_loss:.6f}' if a_loss is not None else 'n/a'
            self.log.info(f'[Train {self.step_count}] Q-loss={q_loss:.6f}  actor-loss={a_txt}')

    # ------------------------------------------------------------------
    def train_step(self):
        cfg, dev = self.cfg, self.device
        s, a, r, sn, d = self.replay.sample(cfg.batch_size)
        s_t = torch.from_numpy(s).to(dev)
        a_t = torch.from_numpy(a).to(dev)
        r_t = torch.from_numpy(r).to(dev)
        sn_t = torch.from_numpy(sn).to(dev)
        d_t = torch.from_numpy(d).to(dev)

        with self.train_lock:
            # Dynamic GA tolerance from the actor's TD error (decays geometrically).
            tau_dyn = None
            if self.actor is not None:
                with torch.no_grad():
                    q_next_actor = self.q_target(sn_t, self.actor(sn_t))
                    td = (r_t + cfg.gamma * (1 - d_t) * q_next_actor - self.qnet(s_t, a_t)).abs()
                tau_dyn = td.mean().item() * cfg.k1 * (cfg.k2 ** self.step_count)

            # a' = argmax_a Q(s', a) for the whole batch in one batched call.
            a_prime = ga_argmax_action(self.qnet, sn_t, a_bounds=(-1.0, 1.0), iters=cfg.ga_iters,
                                       lr=cfg.ga_lr, device=dev, warmstart=a[:, 0],
                                       tau_dynamic=tau_dyn)
            a_prime_t = torch.as_tensor(a_prime, dtype=torch.float32, device=dev).unsqueeze(1)

            with torch.no_grad():
                target = r_t + cfg.gamma * (1 - d_t) * self.q_target(sn_t, a_prime_t)

            loss = F.mse_loss(self.qnet(s_t, a_t), target)
            self.q_opt.zero_grad(set_to_none=True)
            loss.backward()
            self.q_opt.step()

            actor_loss = None
            if self.actor is not None:
                a_pred = self.actor(sn_t)
                with torch.no_grad():
                    q_star = self.qnet(sn_t, a_prime_t)
                imitation = F.mse_loss(a_pred, a_prime_t)          # pi(s) ~ a*
                value = F.mse_loss(self.qnet(sn_t, a_pred), q_star)  # Q(s, pi(s)) ~ Q(s, a*)
                actor_loss = imitation + cfg.actor_alpha * value
                self.actor_opt.zero_grad(set_to_none=True)
                actor_loss.backward()
                self.actor_opt.step()
                self.qnet.zero_grad(set_to_none=True)  # value term also reached the critic

            self.soft_update(self.qnet, self.q_target, cfg.tau)
            self.sync_live()
            self.step_count += 1

        self.last_loss = (loss.item(), actor_loss.item() if actor_loss is not None else None)
        return self.last_loss

    def sync_live(self) -> None:
        """Copy learner weights into the networks used by the control loop."""
        with self.live_lock:
            self.qnet_live.load_state_dict(self.qnet.state_dict())
            if self.actor is not None:
                self.actor_live.load_state_dict(self.actor.state_dict())

    @staticmethod
    @torch.no_grad()
    def soft_update(src, dst, tau: float) -> None:
        """Polyak averaging: dst <- (1 - tau) * dst + tau * src."""
        for p, tp in zip(src.parameters(), dst.parameters()):
            tp.lerp_(p, tau)
