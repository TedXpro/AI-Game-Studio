"""Turns positions into network inputs seen from the side of the player to move."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from src.sim.board import BoardSpec, QuoridorState


PLANE_NAMES: tuple[str, ...] = (
    "own pawn",
    "other pawn",
    "wall below cell",
    "wall right of cell",
    "own walls left",
    "other walls left",
    "game progress",
)
NEVER_SET_BIT: int = 62


class StateEncoder:
    """Encodes batches of positions and converts actions between points of view.

    Player 1's board is turned by 180 degrees, so the network always plays upwards and
    only has to learn the game from one side.
    """

    def __init__(self, spec: BoardSpec) -> None:
        """Precomputes bit lookups and action permutations.

        Args:
            spec: Board tables.
        """
        self.spec = spec
        self.shape = (len(PLANE_NAMES), spec.size, spec.size)
        self._lookups = np.stack([self._bit_lookup(False), self._bit_lookup(True)])

    def _bit_lookup(self, turned: bool) -> NDArray[np.int64]:
        """Lists which bit each encoded cell reads, for both pawns and both wall planes."""
        cells = np.arange(self.spec.cells).reshape(self.spec.size, self.spec.size)
        if not turned:
            return np.stack([cells.ravel()] * 4)
        south = np.full_like(cells, NEVER_SET_BIT)
        east = np.full_like(cells, NEVER_SET_BIT)
        south[:-1] = cells[:-1][::-1, ::-1]
        east[:, :-1] = cells[:, :-1][::-1, ::-1]
        pawn = cells[::-1, ::-1].ravel()
        return np.stack([pawn, pawn, south.ravel(), east.ravel()])

    @cached_property
    def turned_actions(self) -> NDArray[np.int64]:
        """Action index after turning the board by 180 degrees (its own inverse)."""
        cells = np.arange(self.spec.cells)[::-1]
        slots = np.arange(self.spec.slots)[::-1]
        start = self.spec.cells
        return np.concatenate([cells, start + slots, start + self.spec.slots + slots])

    @cached_property
    def mirrored_actions(self) -> NDArray[np.int64]:
        """Action index after mirroring the board left to right (its own inverse)."""
        size, side = self.spec.size, self.spec.slots_per_side
        cells = np.arange(self.spec.cells).reshape(size, size)[:, ::-1].ravel()
        slots = np.arange(self.spec.slots).reshape(side, side)[:, ::-1].ravel()
        start = self.spec.cells
        return np.concatenate([cells, start + slots, start + self.spec.slots + slots])

    def encode(self, states: Sequence[QuoridorState]) -> NDArray[np.float32]:
        """Encodes positions as image-like planes from the mover's point of view.

        Args:
            states: Positions to encode.

        Returns:
            Array of shape (len(states), planes, size, size).
        """
        spec = self.spec
        everything = (1 << spec.cells) - 1
        south_edge, east_edge = spec.initial_state().passages[1:]
        masks = np.empty((len(states), 4), dtype=np.int64)
        scalars = np.empty((len(states), 3), dtype=np.float32)
        movers = np.empty(len(states), dtype=np.int64)
        budget = max(1, spec.walls_per_player)
        for row, state in enumerate(states):
            me = state.to_move
            movers[row] = me
            masks[row] = (
                state.pawns[me],
                state.pawns[1 - me],
                everything & south_edge & ~state.passages.open_south,
                everything & east_edge & ~state.passages.open_east,
            )
            scalars[row] = (
                state.walls_left[me] / budget,
                state.walls_left[1 - me] / budget,
                state.ply / spec.max_plies,
            )
        planes = np.empty((len(states), len(PLANE_NAMES), spec.cells), dtype=np.float32)
        planes[:, :4] = (masks[:, :, None] >> self._lookups[movers]) & 1
        planes[:, 4:] = scalars[:, :, None]
        return planes.reshape(len(states), *self.shape)

    def mirror_planes(self, planes: NDArray[np.float32]) -> NDArray[np.float32]:
        """Mirrors encoded positions left to right for training-data augmentation.

        Args:
            planes: Encoded batch of shape (batch, planes, size, size).

        Returns:
            Mirrored copy; walls right of a cell move to the neighbouring column.
        """
        mirrored = planes[..., ::-1].copy()
        mirrored[:, 3, :, :-1] = planes[:, 3, :, :-1][..., ::-1]
        mirrored[:, 3, :, -1] = 0.0
        return mirrored
