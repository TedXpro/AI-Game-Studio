"""Dual-head residual network that suggests moves and predicts the winner."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
import torch
from torch import nn

from src.sim.board import BoardSpec
from src.sim.encoding import PLANE_NAMES


@dataclass(frozen=True)
class NetConfig:
    """Board and layer sizes needed to rebuild a network from a checkpoint."""

    board_size: int = 5
    walls_per_player: int = 3
    max_plies: int = 60
    channels: int = 48
    blocks: int = 3

    @property
    def spec(self) -> BoardSpec:
        """Board this network was built for."""
        return BoardSpec(self.board_size, self.walls_per_player, self.max_plies)


class ResidualBlock(nn.Module):
    """Two 3x3 convolutions whose output is added to their input."""

    def __init__(self, channels: int) -> None:
        """Creates the convolution pair.

        Args:
            channels: Number of feature maps kept throughout the block.
        """
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Refines feature maps while keeping their shape."""
        return torch.relu(features + self.body(features))


class PolicyValueNet(nn.Module):
    """Shared residual trunk with a move-policy head and a win-value head."""

    def __init__(self, config: NetConfig | None = None) -> None:
        """Builds the network.

        Args:
            config: Layer sizes; uses defaults when None.
        """
        super().__init__()
        self.config = config if config is not None else NetConfig()
        width, cells = self.config.channels, self.config.board_size**2
        self.trunk = nn.Sequential(
            nn.Conv2d(len(PLANE_NAMES), width, 3, padding=1, bias=False),
            nn.BatchNorm2d(width),
            nn.ReLU(),
            *(ResidualBlock(width) for _ in range(self.config.blocks)),
        )
        self.policy_head = nn.Sequential(
            nn.Conv2d(width, 8, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(8 * cells, self.config.spec.action_dim),
        )
        self.value_head = nn.Sequential(
            nn.Conv2d(width, 4, 1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(4 * cells, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
            nn.Tanh(),
        )

    def forward(self, planes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluates encoded positions.

        Args:
            planes: Tensor of shape (batch, planes, size, size).

        Returns:
            Move logits of shape (batch, actions) and values in [-1, 1] of shape (batch,).
        """
        features = self.trunk(planes)
        return self.policy_head(features), self.value_head(features).squeeze(1)

    def evaluate(
        self, planes: NDArray[np.float32]
    ) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
        """Evaluates a NumPy batch in inference mode, as needed by the tree search.

        Args:
            planes: Encoded positions of shape (batch, planes, size, size).

        Returns:
            NumPy arrays of move logits and values.
        """
        self.eval()
        with torch.inference_mode():
            logits, values = self(torch.from_numpy(planes))
        return logits.numpy(), values.numpy()

    def save(self, path: str | Path, generation: int = 0) -> None:
        """Writes weights, layer sizes and the training generation to disk.

        Args:
            path: Destination .pt file.
            generation: Number of self-play iterations behind these weights.
        """
        dest = Path(path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "config": asdict(self.config),
            "generation": generation,
            "state_dict": self.state_dict(),
        }
        torch.save(payload, dest)

    @classmethod
    def load(cls, path: str | Path) -> tuple[PolicyValueNet, int]:
        """Rebuilds a network from a checkpoint.

        Args:
            path: Source .pt file.

        Returns:
            Network in evaluation mode and its training generation.
        """
        payload = torch.load(Path(path), map_location="cpu", weights_only=True)
        net = cls(NetConfig(**payload["config"]))
        net.load_state_dict(payload["state_dict"])
        net.eval()
        return net, int(payload["generation"])
