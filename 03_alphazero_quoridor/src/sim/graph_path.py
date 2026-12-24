"""Bitboard flood fill, shortest paths and pawn steps on a grid with walls.

A set of cells is one integer with one bit per cell. Two more integers describe the
passages: `open_south` holds the cells whose southern side is open and `open_east` the
cells whose eastern side is open. Board edges are simply sides that are never open.
"""

from __future__ import annotations

from typing import NamedTuple


UNREACHABLE: int = -1
NORTH, SOUTH, EAST, WEST = range(4)
SIDEWAYS: dict[int, tuple[int, int]] = {
    NORTH: (EAST, WEST),
    SOUTH: (EAST, WEST),
    EAST: (NORTH, SOUTH),
    WEST: (NORTH, SOUTH),
}


class Passages(NamedTuple):
    """Open sides of every cell on a board of the given width."""

    size: int
    open_south: int
    open_east: int


def open_passages(size: int) -> Passages:
    """Builds the passages of a board without any walls.

    Args:
        size: Number of cells along each side of the board.

    Returns:
        Passages where only the outer edges are closed.
    """
    south = (1 << (size * (size - 1))) - 1
    row = (1 << (size - 1)) - 1
    east = sum(row << (size * r) for r in range(size))
    return Passages(size, south, east)


def step(passages: Passages, cell: int, direction: int) -> int:
    """Moves a set of cells one step in a direction, dropping blocked cells.

    Args:
        passages: Open sides of the board.
        cell: Bitboard of the cells to move.
        direction: One of NORTH, SOUTH, EAST or WEST.

    Returns:
        Bitboard of the cells reached, or 0 when the way is blocked.
    """
    if direction == NORTH:
        return (cell >> passages.size) & passages.open_south
    if direction == SOUTH:
        return (cell & passages.open_south) << passages.size
    if direction == EAST:
        return (cell & passages.open_east) << 1
    return (cell >> 1) & passages.open_east


def neighbours(passages: Passages, cells: int) -> int:
    """Returns every cell one step away from any of the given cells.

    Args:
        passages: Open sides of the board.
        cells: Bitboard of starting cells.

    Returns:
        Bitboard of directly reachable cells.
    """
    size, south, east = passages
    return (
        ((cells >> size) & south)
        | ((cells & south) << size)
        | ((cells & east) << 1)
        | ((cells >> 1) & east)
    )


def shortest_distance(passages: Passages, start: int, goal: int) -> int:
    """Counts the steps from a cell to the nearest goal cell, ignoring pawns.

    Args:
        passages: Open sides of the board.
        start: Bitboard holding the starting cell.
        goal: Bitboard of all goal cells.

    Returns:
        Number of steps, or UNREACHABLE when no route exists.
    """
    seen = start
    frontier = start
    distance = 0
    while not frontier & goal:
        frontier = neighbours(passages, frontier) & ~seen
        if not frontier:
            return UNREACHABLE
        seen |= frontier
        distance += 1
    return distance


def shortest_path(passages: Passages, start: int, goal: int) -> list[int]:
    """Finds one shortest route from a cell to the nearest goal cell.

    Args:
        passages: Open sides of the board.
        start: Bitboard holding the starting cell.
        goal: Bitboard of all goal cells.

    Returns:
        Single-cell bitboards from start to goal, or an empty list when unreachable.
    """
    layers = [start]
    seen = start
    while not layers[-1] & goal:
        frontier = neighbours(passages, layers[-1]) & ~seen
        if not frontier:
            return []
        seen |= frontier
        layers.append(frontier)
    path = [lowest_cell(layers[-1] & goal)]
    for layer in reversed(layers[:-1]):
        path.append(lowest_cell(neighbours(passages, path[-1]) & layer))
    path.reverse()
    return path


def path_crossings(size: int, path: list[int]) -> tuple[int, int]:
    """Lists the cell sides a route passes through, so walls can be tested against it.

    Args:
        size: Number of cells along each side of the board.
        path: Route as single-cell bitboards.

    Returns:
        Bitboards of the southern and eastern sides used by the route.
    """
    south = 0
    east = 0
    for a, b in zip(path, path[1:]):
        upper_left = min(a, b)
        if max(a, b) == upper_left << size:
            south |= upper_left
        else:
            east |= upper_left
    return south, east


def lowest_cell(cells: int) -> int:
    """Isolates the lowest set bit of a bitboard.

    Args:
        cells: Non-empty bitboard.

    Returns:
        Bitboard holding exactly one cell.
    """
    return cells & -cells
