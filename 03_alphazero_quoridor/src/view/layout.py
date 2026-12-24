"""Pixel positions of cells and walls, and the way back from a mouse click to an action."""

from __future__ import annotations

from dataclasses import dataclass

import pygame

from src.sim.board import BoardSpec


@dataclass(frozen=True)
class BoardLayout:
    """Places a board of any size inside a square drawing area."""

    spec: BoardSpec
    pixels: int = 640
    margin: int = 40
    gap: int = 18

    @property
    def cell(self) -> int:
        """Side length of one cell."""
        free = self.pixels - 2 * self.margin - self.gap * (self.spec.size - 1)
        return free // self.spec.size

    @property
    def pitch(self) -> int:
        """Distance between the left edges of neighbouring cells."""
        return self.cell + self.gap

    def cell_rect(self, action: int) -> pygame.Rect:
        """Returns the rectangle of a cell."""
        row, col = divmod(action, self.spec.size)
        left, top = self.margin + col * self.pitch, self.margin + row * self.pitch
        return pygame.Rect(left, top, self.cell, self.cell)

    def wall_rect(self, action: int) -> pygame.Rect:
        """Returns the rectangle of a wall, which spans two cells and the gap between them."""
        row, col, horizontal = self.spec.describe_wall(action)
        left, top = self.margin + col * self.pitch, self.margin + row * self.pitch
        length = 2 * self.cell + self.gap
        if horizontal:
            return pygame.Rect(left, top + self.cell, length, self.gap)
        return pygame.Rect(left + self.cell, top, self.gap, length)

    def action_at(self, position: tuple[int, int]) -> int | None:
        """Finds the action under the mouse.

        A point in the gap below a cell means a horizontal wall and a point in the gap to
        its right means a vertical wall. The nearer half of the cell picks the slot.

        Args:
            position: Mouse position in pixels.

        Returns:
            Cell or wall action, or None outside the board and at gap crossings.
        """
        size, side = self.spec.size, self.spec.slots_per_side
        col, in_col = divmod(position[0] - self.margin, self.pitch)
        row, in_row = divmod(position[1] - self.margin, self.pitch)
        if not (0 <= row < size and 0 <= col < size):
            return None
        in_gap = (in_row >= self.cell, in_col >= self.cell)
        if in_gap == (False, False):
            return row * size + col
        if in_gap == (True, False) and row < side:
            slot = col if in_col >= self.cell // 2 else col - 1
            return self.spec.wall_action(row, min(max(slot, 0), side - 1), True)
        if in_gap == (False, True) and col < side:
            slot = row if in_row >= self.cell // 2 else row - 1
            return self.spec.wall_action(min(max(slot, 0), side - 1), col, False)
        return None


def action_name(spec: BoardSpec, action: int) -> str:
    """Names an action with chess-like coordinates, counting rows from the bottom.

    Args:
        spec: Board tables.
        action: Action index.

    Returns:
        Text such as "move c3" or "wall b2 flat".
    """
    if not spec.is_wall(action):
        row, col = divmod(action, spec.size)
        return f"move {chr(97 + col)}{spec.size - row}"
    row, col, horizontal = spec.describe_wall(action)
    kind = "flat" if horizontal else "upright"
    return f"wall {chr(97 + col)}{spec.size - 1 - row} {kind}"
