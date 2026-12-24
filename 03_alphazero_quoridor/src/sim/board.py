"""Board dimensions, precomputed masks and action numbering for Quoridor."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

from src.sim.graph_path import Passages, open_passages


NO_WINNER: int = -1
DRAW: int = 2


class QuoridorState(NamedTuple):
    """Immutable position; player 0 travels to the top row, player 1 to the bottom row."""

    pawns: tuple[int, int]
    walls_left: tuple[int, int]
    horizontal: int
    vertical: int
    passages: Passages
    to_move: int
    ply: int
    winner: int


def _wall_points(row: int, col: int, horizontal: bool) -> list[tuple[int, int]]:
    """Lists the grid corners at both ends and in the middle of a wall."""
    if horizontal:
        return [(row + 1, col + offset) for offset in range(3)]
    return [(row + offset, col + 1) for offset in range(3)]


@dataclass(frozen=True)
class BoardSpec:
    """Board size, wall budget and move limit, plus tables derived from them.

    Actions 0 to size^2 - 1 move the pawn to that cell. They are followed by one action
    per horizontal wall slot and then one per vertical wall slot.
    """

    size: int = 5
    walls_per_player: int = 3
    max_plies: int = 60

    @property
    def cells(self) -> int:
        """Number of cells on the board."""
        return self.size * self.size

    @property
    def slots_per_side(self) -> int:
        """Number of wall slots along each side."""
        return self.size - 1

    @property
    def slots(self) -> int:
        """Number of wall slots per orientation."""
        return self.slots_per_side**2

    @property
    def action_dim(self) -> int:
        """Total number of action indices."""
        return self.cells + 2 * self.slots

    @cached_property
    def goals(self) -> tuple[int, int]:
        """Goal row bitboards for both players."""
        row = (1 << self.size) - 1
        return row, row << (self.size * (self.size - 1))

    @cached_property
    def slot_first_column(self) -> int:
        """Slot bitboard of the leftmost column."""
        side = self.slots_per_side
        return sum(1 << (side * r) for r in range(side))

    @cached_property
    def slot_last_column(self) -> int:
        """Slot bitboard of the rightmost column."""
        return self.slot_first_column << (self.slots_per_side - 1)

    @cached_property
    def wall_sides(self) -> tuple[tuple[int, int], ...]:
        """Southern and eastern cell sides closed by each wall action."""
        sides: list[tuple[int, int]] = []
        for horizontal in (True, False):
            for slot in range(self.slots):
                row, col = divmod(slot, self.slots_per_side)
                cell = 1 << (row * self.size + col)
                pair = cell | (cell << 1) if horizontal else cell | (cell << self.size)
                sides.append((pair, 0) if horizontal else (0, pair))
        return tuple(sides)

    @cached_property
    def wall_contacts(self) -> tuple[tuple[int, ...], ...]:
        """Walls touching each of the three points of every wall action.

        The board edge counts as one extra wall, stored in the bit after the last slot.
        """
        edge = 1 << (2 * self.slots)
        points = [_wall_points(*self.describe_wall(self.cells + i)) for i in range(2 * self.slots)]
        return tuple(
            tuple(
                edge
                if 0 in point or self.size in point
                else sum(1 << i for i, others in enumerate(points) if point in others)
                for point in own
            )
            for own in points
        )

    def is_wall(self, action: int) -> bool:
        """Tells whether an action places a wall."""
        return action >= self.cells

    def wall_action(self, row: int, col: int, horizontal: bool) -> int:
        """Returns the action index of a wall.

        Args:
            row: Slot row counted from the top.
            col: Slot column counted from the left.
            horizontal: True for a horizontal wall.
        """
        offset = 0 if horizontal else self.slots
        return self.cells + offset + row * self.slots_per_side + col

    def describe_wall(self, action: int) -> tuple[int, int, bool]:
        """Splits a wall action into slot row, slot column and orientation flag."""
        orientation, slot = divmod(action - self.cells, self.slots)
        row, col = divmod(slot, self.slots_per_side)
        return row, col, orientation == 0

    def initial_state(self) -> QuoridorState:
        """Places both pawns in the middle of their home rows with player 0 to move."""
        middle = self.size // 2
        top = 1 << middle
        bottom = 1 << (self.size * (self.size - 1) + middle)
        budget = (self.walls_per_player, self.walls_per_player)
        return QuoridorState(
            (bottom, top), budget, 0, 0, open_passages(self.size), 0, 0, NO_WINNER
        )
