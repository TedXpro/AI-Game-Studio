"""Legal Quoridor moves, wall placement checks and state transitions."""

from __future__ import annotations

from src.sim.board import DRAW, NO_WINNER, BoardSpec, QuoridorState
from src.sim.graph_path import (
    SIDEWAYS,
    UNREACHABLE,
    Passages,
    neighbours,
    path_crossings,
    shortest_distance,
    shortest_path,
    step,
)


def pawn_targets(passages: Passages, own: int, other: int) -> int:
    """Finds every cell the pawn may move to, including jumps over the other pawn.

    Args:
        passages: Open sides of the board.
        own: Bitboard of the moving pawn.
        other: Bitboard of the opposing pawn.

    Returns:
        Bitboard of legal destinations.
    """
    targets = neighbours(passages, own)
    if not targets & other:
        return targets
    direction = next(d for d in range(4) if step(passages, own, d) == other)
    straight = step(passages, other, direction)
    if straight:
        return (targets & ~other) | straight
    left, right = SIDEWAYS[direction]
    return (targets & ~other) | step(passages, other, left) | step(passages, other, right)


def distances_to_goal(spec: BoardSpec, state: QuoridorState) -> tuple[int, int]:
    """Returns both players' shortest distances to their goal rows, ignoring pawns."""
    return (
        shortest_distance(state.passages, state.pawns[0], spec.goals[0]),
        shortest_distance(state.passages, state.pawns[1], spec.goals[1]),
    )


def _close_sides(passages: Passages, sides: tuple[int, int]) -> Passages:
    """Returns the passages after closing the given southern and eastern sides."""
    return Passages(
        passages.size, passages.open_south & ~sides[0], passages.open_east & ~sides[1]
    )


def _free_slots(spec: BoardSpec, state: QuoridorState) -> tuple[int, int]:
    """Returns slot bitboards where walls fit without touching or crossing others."""
    side = spec.slots_per_side
    taken = state.horizontal | state.vertical
    beside = ((state.horizontal & ~spec.slot_last_column) << 1) | (
        (state.horizontal & ~spec.slot_first_column) >> 1
    )
    stacked = (state.vertical << side) | (state.vertical >> side)
    everything = (1 << spec.slots) - 1
    return everything & ~(taken | beside), everything & ~(taken | stacked)


def _traps_player(spec: BoardSpec, state: QuoridorState, index: int, player: int) -> bool:
    """Checks by flood fill whether a wall would cut a player off from the goal row."""
    passages = _close_sides(state.passages, spec.wall_sides[index])
    return shortest_distance(passages, state.pawns[player], spec.goals[player]) == UNREACHABLE


def legal_walls(spec: BoardSpec, state: QuoridorState) -> list[int]:
    """Lists every wall the player to move may place.

    Two cheap checks avoid most flood fills. A wall cannot trap a player if it misses one
    known route of that player, and it cannot close off any area unless it touches the
    board edge or other walls at two or more points.

    Args:
        spec: Board tables.
        state: Current position.

    Returns:
        Legal wall action indices in increasing order.
    """
    if state.walls_left[state.to_move] == 0:
        return []
    routes = [
        path_crossings(spec.size, shortest_path(state.passages, state.pawns[p], spec.goals[p]))
        for p in (0, 1)
    ]
    placed = state.horizontal | (state.vertical << spec.slots) | (1 << (2 * spec.slots))
    free_horizontal, free_vertical = _free_slots(spec, state)
    free = free_horizontal | (free_vertical << spec.slots)
    walls: list[int] = []
    for index, (south, east) in enumerate(spec.wall_sides):
        if not (free >> index) & 1:
            continue
        threatened = [p for p in (0, 1) if south & routes[p][0] or east & routes[p][1]]
        if threatened:
            touched = sum(point & placed != 0 for point in spec.wall_contacts[index])
            if touched > 1 and any(_traps_player(spec, state, index, p) for p in threatened):
                continue
        walls.append(spec.cells + index)
    return walls


def legal_actions(spec: BoardSpec, state: QuoridorState) -> list[int]:
    """Lists every legal action, pawn moves first.

    A pawn that is boxed in and has no walls left passes by staying on its own cell.

    Args:
        spec: Board tables.
        state: Current position, which must not be finished.

    Returns:
        Non-empty list of action indices.
    """
    own = state.pawns[state.to_move]
    targets = pawn_targets(state.passages, own, state.pawns[1 - state.to_move])
    moves = [cell for cell in range(spec.cells) if (targets >> cell) & 1]
    return moves + legal_walls(spec, state) or [own.bit_length() - 1]


def apply_action(spec: BoardSpec, state: QuoridorState, action: int) -> QuoridorState:
    """Plays a legal action and returns the next position.

    Args:
        spec: Board tables.
        state: Position before the action.
        action: Legal action index.

    Returns:
        Position with the other player to move, or with the winner filled in.
    """
    mover = state.to_move
    ply = state.ply + 1
    winner = DRAW if ply >= spec.max_plies else NO_WINNER
    if not spec.is_wall(action):
        cell = 1 << action
        pawns = (cell, state.pawns[1]) if mover == 0 else (state.pawns[0], cell)
        if cell & spec.goals[mover]:
            winner = mover
        return state._replace(pawns=pawns, to_move=1 - mover, ply=ply, winner=winner)

    index = action - spec.cells
    budget = list(state.walls_left)
    budget[mover] -= 1
    horizontal, vertical = state.horizontal, state.vertical
    if index < spec.slots:
        horizontal |= 1 << index
    else:
        vertical |= 1 << (index - spec.slots)
    return QuoridorState(
        state.pawns,
        (budget[0], budget[1]),
        horizontal,
        vertical,
        _close_sides(state.passages, spec.wall_sides[index]),
        1 - mover,
        ply,
        winner,
    )
