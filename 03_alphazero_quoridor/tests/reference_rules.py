"""Slow coordinate-based Quoridor rules used to cross-check the bitboard engine."""

from __future__ import annotations

from src.sim.board import BoardSpec, QuoridorState


Cell = tuple[int, int]
STEPS: tuple[Cell, ...] = ((-1, 0), (1, 0), (0, 1), (0, -1))


class ReferenceBoard:
    """Rebuilds a position from pawns and wall lists only, ignoring cached passages."""

    def __init__(self, spec: BoardSpec, state: QuoridorState) -> None:
        """Reads pawn cells and walls out of a bitboard position.

        Args:
            spec: Board tables.
            state: Position to rebuild.
        """
        self.spec = spec
        self.state = state
        self.pawns = [divmod(p.bit_length() - 1, spec.size) for p in state.pawns]
        side = spec.slots_per_side
        slots = [divmod(i, side) for i in range(spec.slots)]
        self.walls = {
            (r, c, flat)
            for flat, bits in ((True, state.horizontal), (False, state.vertical))
            for i, (r, c) in enumerate(slots)
            if (bits >> i) & 1
        }

    def is_open(self, cell: Cell, move: Cell, walls: set[tuple[int, int, bool]]) -> bool:
        """Checks one step for board edges and for both walls that could block it."""
        row, col = cell[0] + move[0], cell[1] + move[1]
        if not (0 <= row < self.spec.size and 0 <= col < self.spec.size):
            return False
        top, left = min(cell[0], row), min(cell[1], col)
        if move[0]:
            return (top, left, True) not in walls and (top, left - 1, True) not in walls
        return (top, left, False) not in walls and (top - 1, left, False) not in walls

    def can_finish(self, player: int, walls: set[tuple[int, int, bool]]) -> bool:
        """Searches cell by cell for any route to the player's goal row."""
        goal = 0 if player == 0 else self.spec.size - 1
        stack = [self.pawns[player]]
        seen = set(stack)
        while stack:
            cell = stack.pop()
            if cell[0] == goal:
                return True
            for move in STEPS:
                target = (cell[0] + move[0], cell[1] + move[1])
                if target not in seen and self.is_open(cell, move, walls):
                    seen.add(target)
                    stack.append(target)
        return False

    def pawn_cells(self) -> set[Cell]:
        """Lists pawn destinations, following the official jump rules literally."""
        me = self.state.to_move
        own, other = self.pawns[me], self.pawns[1 - me]
        targets: set[Cell] = set()
        for move in STEPS:
            if not self.is_open(own, move, self.walls):
                continue
            cell = (own[0] + move[0], own[1] + move[1])
            if cell != other:
                targets.add(cell)
            elif self.is_open(other, move, self.walls):
                targets.add((other[0] + move[0], other[1] + move[1]))
            else:
                for side in STEPS:
                    if side[0] * move[0] + side[1] * move[1] == 0:
                        if self.is_open(other, side, self.walls):
                            targets.add((other[0] + side[0], other[1] + side[1]))
        return targets

    def wall_fits(self, row: int, col: int, flat: bool) -> bool:
        """Checks that a wall overlaps nothing and leaves both players a route."""
        overlaps = [(row, col, True), (row, col, False)]
        if flat:
            overlaps += [(row, col - 1, True), (row, col + 1, True)]
        else:
            overlaps += [(row - 1, col, False), (row + 1, col, False)]
        if any(wall in self.walls for wall in overlaps):
            return False
        walls = self.walls | {(row, col, flat)}
        return self.can_finish(0, walls) and self.can_finish(1, walls)

    def legal_actions(self) -> set[int]:
        """Lists legal actions with the same numbering as the engine under test."""
        spec = self.spec
        actions = {row * spec.size + col for row, col in self.pawn_cells()}
        if self.state.walls_left[self.state.to_move] > 0:
            side = range(spec.slots_per_side)
            actions |= {
                spec.wall_action(row, col, flat)
                for row in side
                for col in side
                for flat in (True, False)
                if self.wall_fits(row, col, flat)
            }
        row, col = self.pawns[self.state.to_move]
        return actions or {row * spec.size + col}
