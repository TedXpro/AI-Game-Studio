"""Saves the complete training state, so an interrupted run continues exactly."""

from __future__ import annotations

from dataclasses import asdict, fields
import os
from pathlib import Path

import torch

from src.ai.learner import Learner, ReplayWindow
from src.ai.self_play import GameRecords


PROGRESS_FILENAME: str = "progress.tmp.pt"
ARRAY_FIELDS: tuple[str, ...] = ("planes", "policies", "values")


def _pack(records: GameRecords) -> dict[str, object]:
    """Converts records to tensors and lists, which load without running any code."""
    packed = {field.name: getattr(records, field.name) for field in fields(records)}
    return packed | {name: torch.from_numpy(packed[name]) for name in ARRAY_FIELDS}


def _unpack(packed: dict[str, object]) -> GameRecords:
    """Converts stored tensors back to NumPy arrays."""
    return GameRecords(**(packed | {name: packed[name].numpy() for name in ARRAY_FIELDS}))


def save_progress(
    folder: Path, learner: Learner, window: ReplayWindow, champion: Path, history: object
) -> None:
    """Writes everything the next iteration depends on.

    The file is written under another name first, so a power cut cannot damage it.

    Args:
        folder: Checkpoint folder of the run.
        learner: Learner holding the network, optimizer and random state.
        window: Recent self-play games.
        champion: Current champion checkpoint.
        history: Metrics dataclass of all finished iterations.
    """
    payload = {
        "net": learner.net.state_dict(),
        "optimizer": learner.optimizer.state_dict(),
        "sampling": learner.rng.bit_generator.state,
        "window": [_pack(records) for records in window.records],
        "champion": torch.load(champion, map_location="cpu", weights_only=True),
        "history": asdict(history),
    }
    unfinished = folder / "progress.partial.pt"
    torch.save(payload, unfinished)
    os.replace(unfinished, folder / PROGRESS_FILENAME)


def load_progress(
    folder: Path, learner: Learner, window: ReplayWindow, champion: Path
) -> dict[str, list]:
    """Restores the state written by `save_progress`.

    Args:
        folder: Checkpoint folder of the interrupted run.
        learner: Freshly created learner that receives the stored state.
        window: Empty window that receives the stored games.
        champion: Path where the stored champion is written back.

    Returns:
        Metrics of all finished iterations.
    """
    payload = torch.load(folder / PROGRESS_FILENAME, map_location="cpu", weights_only=True)
    learner.net.load_state_dict(payload["net"])
    learner.optimizer.load_state_dict(payload["optimizer"])
    learner.rng.bit_generator.state = payload["sampling"]
    for packed in payload["window"]:
        window.add(_unpack(packed))
    torch.save(payload["champion"], champion)
    return payload["history"]
