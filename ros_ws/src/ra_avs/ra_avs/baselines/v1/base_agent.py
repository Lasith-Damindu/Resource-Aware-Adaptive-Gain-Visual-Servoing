# Copyright (c) 2026 Lasith Damindu. MIT License (see LICENSE).
"""
Common interface for agents that choose the IBVS gain lambda.

Per control step the node calls::

    gain, info = agent.act(state)   # closes (s_{t-1}, a_{t-1}, r_{t-1}, s_t)
    agent.observe(reward)           # reward for the action just taken

so stored transitions always pair an action with the state it was chosen in.
"""
from __future__ import annotations


class GainAgent:
    def __init__(self, logger=None):
        self.log = logger

    def _info(self, msg: str) -> None:
        if self.log:
            self.log.info(msg)

    def _warn(self, msg: str) -> None:
        if self.log:
            self.log.warning(msg)

    # --- interface ----------------------------------------------------------
    def act(self, state):  # -> (gain: float, info)
        raise NotImplementedError

    def observe(self, reward: float, done: bool = False) -> None:
        raise NotImplementedError

    def reset_episode(self) -> None:
        """Drop the pending transition (e.g. target lost), so no transition spans the gap."""

    def load(self) -> None:
        pass

    def save(self) -> None:
        pass

    def close(self) -> None:
        pass
