"""Multi-step returns for held actions and decoupled Double-DQN targets."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np
from numpy.typing import NDArray
import torch

from src.ai.q_network import QNetwork
from src.ai.replay_buffer import TransitionBatch


@dataclass
class PendingDecision:
    """A decision whose multi-step return is still being accumulated."""

    state: NDArray[np.float32]
    action: int
    discounted_return: float = 0.0
    ticks: int = 0


class MultiStepWindow:
    """Turns per-tick rewards into one multi-step transition per held decision."""

    def __init__(self, action_hold: int, decisions: int, gamma: float) -> None:
        """Sizes the window that every return covers.

        Args:
            action_hold: Number of ticks each chosen action is held.
            decisions: Number of consecutive decisions one return spans.
            gamma: Per-tick discount factor.
        """
        self.action_hold = action_hold
        self.window_ticks = action_hold * decisions
        self.gamma = gamma
        self._pending: deque[PendingDecision] = deque()
        self._ticks_into_hold = 0

    def clear(self) -> None:
        """Drops unfinished windows at an episode boundary."""
        self._pending.clear()
        self._ticks_into_hold = 0

    def add_tick(
        self,
        state: NDArray[np.float32],
        action: int,
        reward: float,
        terminated: bool,
    ) -> list[PendingDecision]:
        """Adds one simulation tick and returns every decision whose window is complete.

        Args:
            state: Observation before the tick.
            action: Action applied during the tick.
            reward: Reward earned by the tick.
            terminated: True if the drone crashed on this tick.

        Returns:
            Completed decisions, including all pending ones after a crash.
        """
        if self._ticks_into_hold == 0:
            self._pending.append(PendingDecision(state, action))
        self._ticks_into_hold = (self._ticks_into_hold + 1) % self.action_hold
        for decision in self._pending:
            decision.discounted_return += self.gamma**decision.ticks * reward
            decision.ticks += 1
        if terminated:
            completed = list(self._pending)
            self.clear()
            return completed
        if self._pending[0].ticks == self.window_ticks:
            return [self._pending.popleft()]
        return []


def compute_double_dqn_targets(
    online_net: QNetwork,
    target_net: QNetwork,
    batch: TransitionBatch,
    discount: float,
) -> torch.Tensor:
    """Computes decoupled Double-DQN Bellman targets without gradient tracking.

    Args:
        online_net: Active policy network selecting greedy next-state actions.
        target_net: Slowly-updated target network evaluating chosen actions.
        batch: Sampled off-policy transition mini-batch.
        discount: Discount applied to the state at the end of each return window.

    Returns:
        Target Q-value tensor of shape (batch_size,).
    """
    with torch.no_grad():
        next_online_q = online_net(batch.next_states)
        best_next_actions = next_online_q.argmax(dim=1, keepdim=True)
        next_target_q = target_net(batch.next_states).gather(1, best_next_actions).squeeze(1)
        return batch.rewards + discount * (1.0 - batch.dones) * next_target_q
