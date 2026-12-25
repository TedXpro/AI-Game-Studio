"""Replay window and gradient updates for the policy-value network."""

from __future__ import annotations

from collections import deque

import numpy as np
from numpy.typing import NDArray
import torch
from torch.nn import functional

from src.ai.policy_value_net import PolicyValueNet
from src.ai.self_play import GameRecords
from src.sim.encoding import StateEncoder


class ReplayWindow:
    """Keeps the training examples of the most recent iterations."""

    def __init__(self, iterations: int) -> None:
        """Creates an empty window.

        Args:
            iterations: Number of recent iterations to keep.
        """
        self.records: deque[GameRecords] = deque(maxlen=iterations)

    def add(self, records: GameRecords) -> None:
        """Adds one iteration, dropping the oldest when the window is full."""
        self.records.append(records)

    def joined(self) -> GameRecords:
        """Returns all stored examples as one set of arrays."""
        return GameRecords.merge(list(self.records))


class Learner:
    """Trains a network to predict search results and game outcomes."""

    def __init__(
        self, net: PolicyValueNet, learning_rate: float, weight_decay: float, seed: int
    ) -> None:
        """Creates the optimizer.

        Args:
            net: Network to train in place.
            learning_rate: Initial Adam step size.
            weight_decay: Decoupled weight decay.
            seed: Seed for batch sampling and mirroring.
        """
        self.net = net
        self.encoder = StateEncoder(net.config.spec)
        self.rng = np.random.default_rng(seed)
        self.optimizer = torch.optim.AdamW(
            net.parameters(), lr=learning_rate, weight_decay=weight_decay
        )

    def set_learning_rate(self, learning_rate: float) -> None:
        """Changes the optimizer step size."""
        for group in self.optimizer.param_groups:
            group["lr"] = learning_rate

    def train(self, records: GameRecords, steps: int, batch_size: int) -> tuple[float, float]:
        """Runs gradient steps on random batches.

        Args:
            records: Examples to sample from.
            steps: Number of gradient steps.
            batch_size: Examples per step.

        Returns:
            Average policy loss and value loss.
        """
        self.net.train()
        totals = np.zeros(2)
        for _ in range(steps):
            planes, policies, values = self._sample(records, batch_size)
            logits, predicted = self.net(planes)
            policy_loss = functional.cross_entropy(logits, policies)
            value_loss = functional.mse_loss(predicted, values)
            self.optimizer.zero_grad(set_to_none=True)
            (policy_loss + value_loss).backward()
            self.optimizer.step()
            totals += policy_loss.item(), value_loss.item()
        self.net.eval()
        return float(totals[0] / steps), float(totals[1] / steps)

    def _sample(
        self, records: GameRecords, batch_size: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draws a batch and mirrors half of it left to right."""
        rows = self.rng.integers(0, len(records.values), size=batch_size)
        planes = records.planes[rows].astype(np.float32)
        policies = records.policies[rows].astype(np.float32)
        half = batch_size // 2
        planes[:half] = self.encoder.mirror_planes(planes[:half])
        policies[:half] = policies[:half][:, self.encoder.mirrored_actions]
        return tuple(map(torch.from_numpy, (planes, policies, self._values(records, rows))))

    @staticmethod
    def _values(records: GameRecords, rows: NDArray[np.int64]) -> NDArray[np.float32]:
        """Returns the game results belonging to the sampled rows."""
        return records.values[rows].astype(np.float32)
