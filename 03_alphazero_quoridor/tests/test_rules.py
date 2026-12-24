"""Rule tests: jumps, wall legality, encodings and a full cross-check of legal moves."""

from __future__ import annotations

import numpy as np
import pytest

from src.sim.board import DRAW, NO_WINNER, BoardSpec, QuoridorState
from src.sim.encoding import StateEncoder
from src.sim.graph_path import shortest_distance, shortest_path
from src.sim.rules import apply_action, distances_to_goal, legal_actions, pawn_targets
from tests.reference_rules import ReferenceBoard


def random_positions(spec: BoardSpec, games: int, seed: int) -> list[QuoridorState]:
    """Collects every unfinished position of random games."""
    rng = np.random.default_rng(seed)
    positions: list[QuoridorState] = []
    for _ in range(games):
        state = spec.initial_state()
        while state.winner == NO_WINNER:
            positions.append(state)
            state = apply_action(spec, state, int(rng.choice(legal_actions(spec, state))))
    return positions


def play(spec: BoardSpec, actions: list[int]) -> QuoridorState:
    """Plays a fixed line of actions, checking that each one is legal."""
    state = spec.initial_state()
    for action in actions:
        assert action in legal_actions(spec, state)
        state = apply_action(spec, state, action)
    return state


@pytest.mark.parametrize("size, walls, games", [(5, 3, 60), (5, 8, 40), (7, 6, 12)])
def test_legal_actions_match_slow_reference_rules(size: int, walls: int, games: int) -> None:
    """Compares the bitboard engine with independent rules on every random position."""
    spec = BoardSpec(size=size, walls_per_player=walls)
    for state in random_positions(spec, games, seed=size * 100 + walls):
        fast = legal_actions(spec, state)
        assert len(fast) == len(set(fast))
        assert set(fast) == ReferenceBoard(spec, state).legal_actions()


def test_straight_jump_and_diagonal_jump_behind_a_wall() -> None:
    """Checks that pawns jump straight ahead, or sideways when a wall is behind."""
    spec = BoardSpec()
    facing = play(spec, [17, 7, 12])
    assert {cell for cell in legal_actions(spec, facing) if cell < 25} == {2, 6, 8, 17}
    blocked = play(spec, [17, 7, spec.wall_action(3, 2, True), 12])
    targets = pawn_targets(blocked.passages, blocked.pawns[1], blocked.pawns[0])
    assert targets == sum(1 << cell for cell in (7, 11, 13, 16, 18))
    cornered = play(spec, [17, 7, 12, spec.wall_action(0, 2, True)])
    assert {cell for cell in legal_actions(spec, cornered) if cell < 25} == {6, 8, 11, 13, 17}


def test_reaching_the_goal_wins_and_long_games_are_drawn() -> None:
    """Checks both ways a game can finish."""
    spec = BoardSpec()
    assert play(spec, [17, 1, 12, 0, 7, 1, 2]).winner == 0
    short = BoardSpec(max_plies=4)
    assert play(short, [21, 1, 22, 2]).winner == DRAW


def test_shortest_paths_are_connected_and_as_long_as_the_distance() -> None:
    """Checks that returned routes only use open sides and have minimal length."""
    spec = BoardSpec()
    for state in random_positions(spec, 20, seed=9):
        for player, distance in enumerate(distances_to_goal(spec, state)):
            path = shortest_path(state.passages, state.pawns[player], spec.goals[player])
            assert path[0] == state.pawns[player] and path[-1] & spec.goals[player]
            assert len(path) - 1 == distance
            for a, b in zip(path, path[1:]):
                assert shortest_distance(state.passages, a, b) == 1


def test_encoding_is_identical_for_a_turned_board() -> None:
    """Plays every game from both sides and expects the mover to see the same picture."""
    spec = BoardSpec()
    encoder = StateEncoder(spec)
    rng = np.random.default_rng(4)
    for _ in range(20):
        state = spec.initial_state()
        turned = state._replace(to_move=1)
        while state.winner == NO_WINNER:
            pair = encoder.encode([state, turned])
            np.testing.assert_array_equal(pair[0], pair[1])
            actions = legal_actions(spec, state)
            swapped = sorted(int(encoder.turned_actions[a]) for a in actions)
            assert swapped == sorted(legal_actions(spec, turned))
            action = int(rng.choice(actions))
            state = apply_action(spec, state, action)
            turned = apply_action(spec, turned, int(encoder.turned_actions[action]))


def test_mirroring_planes_matches_playing_the_mirrored_game() -> None:
    """Checks the left-right augmentation against a game played with mirrored actions."""
    spec = BoardSpec()
    encoder = StateEncoder(spec)
    rng = np.random.default_rng(5)
    for _ in range(20):
        state = mirrored = spec.initial_state()
        while state.winner == NO_WINNER:
            expected = encoder.encode([mirrored])
            np.testing.assert_array_equal(encoder.mirror_planes(encoder.encode([state])), expected)
            action = int(rng.choice(legal_actions(spec, state)))
            state = apply_action(spec, state, action)
            mirrored = apply_action(spec, mirrored, int(encoder.mirrored_actions[action]))
