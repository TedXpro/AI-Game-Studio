"""Exports the Quoridor networks and reference positions for the browser version."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

WEB = Path(__file__).resolve().parents[1]
PROJECT = WEB.parent / "03_alphazero_quoridor"
sys.path.insert(0, str(PROJECT))

from src.ai.mcts import BatchedSearch, SearchConfig
from src.ai.players import strongest_action
from src.ai.policy_value_net import PolicyValueNet
from src.ai.trainer import STAGES
from src.sim.board import NO_WINNER, QuoridorState
from src.sim.rules import apply_action, legal_actions


def fuse(conv: nn.Conv2d, norm: nn.BatchNorm2d) -> list[torch.Tensor]:
    """Folds a batch normalization into the convolution before it."""
    scale = norm.weight / torch.sqrt(norm.running_var + norm.eps)
    return [conv.weight * scale[:, None, None, None], norm.bias - norm.running_mean * scale]


def flatten(net: PolicyValueNet) -> np.ndarray:
    """Lists all weights in the order the browser reads them."""
    parts = fuse(net.trunk[0], net.trunk[1])
    for block in net.trunk[3:]:
        parts += fuse(block.body[0], block.body[1]) + fuse(block.body[3], block.body[4])
    for layer in (*net.policy_head, *net.value_head):
        if isinstance(layer, (nn.Conv2d, nn.Linear)):
            parts += [layer.weight, layer.bias]
    return np.concatenate([part.detach().numpy().ravel() for part in parts]).astype("<f4")


def describe(state: QuoridorState) -> dict[str, object]:
    """Writes a position the way the browser stores it."""
    return {
        "pawns": [pawn.bit_length() - 1 for pawn in state.pawns],
        "wallsLeft": list(state.walls_left),
        "horizontal": state.horizontal, "vertical": state.vertical,
        "openSouth": state.passages.open_south, "openEast": state.passages.open_east,
        "toMove": state.to_move, "ply": state.ply, "winner": state.winner,
    }


def reference_rows(net: PolicyValueNet, games: int) -> list[dict[str, object]]:
    """Plays random games and records rules, network outputs and search results."""
    spec = net.config.spec
    rng = np.random.default_rng(5)
    search = BatchedSearch(spec, net.evaluate, SearchConfig(simulations=40))
    rows: list[dict[str, object]] = []
    for _ in range(games):
        state = spec.initial_state()
        while state.winner == NO_WINNER:
            actions = legal_actions(spec, state)
            action = int(rng.choice(actions))
            row: dict[str, object] = {
                "state": describe(state), "legal": actions, "action": action,
                "next": describe(apply_action(spec, state, action)),
            }
            if rng.random() < 0.1:
                logits, values = net.evaluate(search.encoder.encode([state]))
                root = search.run([state])[0]
                row |= {
                    "logits": logits[0].tolist(), "value": float(values[0]),
                    "best": strongest_action(root), "visits": root.visits.tolist(),
                }
            rows.append(row)
            state = apply_action(spec, state, action)
    return rows


def main() -> None:
    """Exports all four stages and the reference file used by the parity test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", type=Path, default=PROJECT / "checkpoints")
    folder = parser.parse_args().checkpoints
    torch.set_num_threads(1)
    stages = []
    for stage, (filename, *_) in STAGES.items():
        net, generation = PolicyValueNet.load(folder / filename)
        weights = flatten(net)
        (WEB / "models" / f"quoridor_stage{stage}.bin").write_bytes(weights.tobytes())
        stages.append({
            "stage": stage, "generation": generation, "floats": int(weights.size),
            "channels": net.config.channels, "blocks": net.config.blocks,
        })
    (WEB / "models" / "quoridor.json").write_text(json.dumps(stages), encoding="utf-8")
    rows = reference_rows(net, 12)
    target = WEB / "tests" / "quoridor_positions.json"
    target.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    print(f"{len(stages)} networks, {len(rows)} positions, "
          f"{sum('best' in row for row in rows)} searched")


if __name__ == "__main__":
    main()
