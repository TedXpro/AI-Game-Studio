"""Double Deep Q-Network agent with epsilon schedule, Polyak sync, and checkpointing."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn

from src.ai.q_network import QNetwork
from src.ai.replay_buffer import ReplayBuffer, TransitionBatch
from src.ai.returns import MultiStepWindow, compute_double_dqn_targets


@dataclass(frozen=True)
class DQNConfig:
    """Hyperparameters governing Double-DQN exploration, optimization, and memory."""

    obs_dim: int = 133
    action_dim: int = 6
    hidden_dim: int = 160
    learning_rate: float = 3e-4
    gamma: float = 0.98
    action_hold: int = 2
    return_decisions: int = 3
    batch_size: int = 64
    buffer_capacity: int = 200_000
    warmup_steps: int = 5_000
    train_frequency: int = 4
    tau: float = 0.005
    max_grad_norm: float = 5.0
    epsilon_start: float = 1.0
    epsilon_end: float = 0.02
    epsilon_decay_steps: int = 100_000


class DQNAgent:
    """Autonomous Double-DQN decision maker and off-policy learner."""

    def __init__(
        self,
        config: DQNConfig | None = None,
        seed: int = 42,
        device: str | None = None,
    ) -> None:
        """Initializes online/target networks, optimizer, and replay memory.

        Args:
            config: Hyperparameter bundle; uses defaults when None.
            seed: Seed for reproducible exploration and network weights.
            device: Optional device string ('cpu' or 'cuda'); auto-detected when None.
        """
        self.config = config if config is not None else DQNConfig()
        torch.manual_seed(seed)
        self._rng = np.random.default_rng(seed)

        resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device(resolved_device)

        self.online_net = QNetwork(
            self.config.obs_dim, self.config.action_dim, self.config.hidden_dim
        ).to(self.device)
        self.target_net = QNetwork(
            self.config.obs_dim, self.config.action_dim, self.config.hidden_dim
        ).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.AdamW(
            self.online_net.parameters(), lr=self.config.learning_rate, weight_decay=1e-5
        )
        self.loss_fn = nn.SmoothL1Loss()
        self.replay_buffer = ReplayBuffer(
            self.config.buffer_capacity, self.config.obs_dim, seed=seed
        )
        self.window = MultiStepWindow(
            self.config.action_hold, self.config.return_decisions, self.config.gamma
        )
        self.action_hold = self.config.action_hold
        self.total_steps = 0
        self.last_loss = 0.0
        self.begin_episode()

    def begin_episode(self) -> None:
        """Forgets the held action and unfinished returns so episodes stay independent."""
        self.window.clear()
        self._hold_ticks_left = 0
        self._held_action = 0
        self._held_q_values = np.zeros(self.config.action_dim, dtype=np.float32)

    @property
    def epsilon(self) -> float:
        """Returns the current exploration probability under linear annealing."""
        progress = min(1.0, self.total_steps / max(1, self.config.epsilon_decay_steps))
        return self.config.epsilon_start + progress * (
            self.config.epsilon_end - self.config.epsilon_start
        )

    def select_action(
        self,
        state: NDArray[np.float32],
        greedy: bool = False,
    ) -> tuple[int, NDArray[np.float32]]:
        """Returns the held action, choosing a new one epsilon-greedily once the hold expires.

        Args:
            state: Current flat observation vector.
            greedy: When True, bypasses epsilon exploration and picks argmax Q(s, a).

        Returns:
            Tuple of (chosen_action_index, q_values_array).
        """
        if self._hold_ticks_left == 0:
            self._held_q_values = self.online_net.predict_single(state, self.device)
            self._held_action = int(np.argmax(self._held_q_values))
            if (not greedy) and (float(self._rng.random()) < self.epsilon):
                self._held_action = int(self._rng.integers(0, self.config.action_dim))
            self._hold_ticks_left = self.action_hold
        self._hold_ticks_left -= 1
        return self._held_action, self._held_q_values

    def record_step(
        self,
        state: NDArray[np.float32],
        action: int,
        reward: float,
        next_state: NDArray[np.float32],
        terminated: bool,
    ) -> float | None:
        """Adds one tick to the multi-step window and trains when scheduled.

        Args:
            state: Pre-action observation vector.
            action: Executed action index.
            reward: Observed scalar reward.
            next_state: Post-action observation vector.
            terminated: True only when episode ended via crash.

        Returns:
            Scalar Huber loss if an optimization step ran, else None.
        """
        for done in self.window.add_tick(state, action, reward, terminated):
            self.replay_buffer.push(
                done.state, done.action, done.discounted_return, next_state, terminated
            )
        self.total_steps += 1
        ready = len(self.replay_buffer) >= max(self.config.warmup_steps, self.config.batch_size)
        if ready and (self.total_steps % self.config.train_frequency == 0):
            return self.optimize_step()
        return None

    def optimize_step(self, batch: TransitionBatch | None = None) -> float:
        """Executes one Double-DQN gradient step and soft-updates the target network.

        Args:
            batch: Optional explicit transition batch; samples from replay memory if None.

        Returns:
            Scalar Huber loss value for telemetry tracking.
        """
        active_batch = (
            batch
            if batch is not None
            else self.replay_buffer.sample(self.config.batch_size, self.device)
        )
        predicted_q = (
            self.online_net(active_batch.states)
            .gather(1, active_batch.actions.unsqueeze(1))
            .squeeze(1)
        )
        discount = self.config.gamma**self.window.window_ticks
        targets = compute_double_dqn_targets(
            self.online_net, self.target_net, active_batch, discount
        )

        loss = self.loss_fn(predicted_q, targets)
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), self.config.max_grad_norm)
        self.optimizer.step()
        self._soft_update_target()

        self.last_loss = float(loss.item())
        return self.last_loss

    def _soft_update_target(self) -> None:
        """Blends online parameters into target parameters using Polyak averaging."""
        tau = self.config.tau
        with torch.no_grad():
            for target_param, online_param in zip(
                self.target_net.parameters(), self.online_net.parameters(), strict=True
            ):
                target_param.data.mul_(1.0 - tau).add_(online_param.data, alpha=tau)

    def save_checkpoint(self, path: str | Path) -> None:
        """Serializes online/target network weights and step counter to disk.

        Args:
            path: Destination file path (.pt).
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "online_state_dict": self.online_net.state_dict(),
            "target_state_dict": self.target_net.state_dict(),
            "total_steps": int(self.total_steps),
            "action_hold": int(self.action_hold),
        }
        torch.save(payload, dest)

    def load_checkpoint(self, path: str | Path) -> None:
        """Restores online/target network weights and step counter from disk.

        Args:
            path: Source checkpoint file path (.pt).
        """
        payload = torch.load(Path(path), map_location=self.device, weights_only=True)
        self.online_net.load_state_dict(payload["online_state_dict"])
        self.target_net.load_state_dict(payload["target_state_dict"])
        self.total_steps = int(payload.get("total_steps", self.config.epsilon_decay_steps))
        self.action_hold = int(payload.get("action_hold", 1))
        self.begin_episode()
