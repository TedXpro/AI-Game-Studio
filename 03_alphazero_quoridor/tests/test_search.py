"""Tests for the tree search, the look-ahead bot, matches and ratings."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
import pytest

from src.ai.arena import MatchResult, play_match, random_openings
from src.ai.mcts import BatchedSearch, SearchConfig
from src.ai.players import LookaheadPlayer, RandomPlayer, strongest_action
from src.ai.policy_value_net import NetConfig, PolicyValueNet
from src.ai.ratings import fit_elo
from src.sim.board import NO_WINNER, BoardSpec, QuoridorState
from src.sim.rules import apply_action, distances_to_goal, legal_actions


SPEC = BoardSpec()


def know_nothing(planes: NDArray[np.float32]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Evaluator without any knowledge: equal move scores and an even position."""
    return np.zeros((len(planes), SPEC.action_dim), np.float32), np.zeros(len(planes), np.float32)


def race_position() -> QuoridorState:
    """Both pawns are one step from their goals, away from each other, player 0 to move."""
    return SPEC.initial_state()._replace(pawns=(1 << 5, 1 << 19), walls_left=(1, 1))


def test_search_takes_a_win_and_blocks_a_loss_without_a_network() -> None:
    """Expects rules and search alone to solve both one-move tactics."""
    search = BatchedSearch(SPEC, know_nothing, SearchConfig(simulations=600))
    winning = race_position()
    losing = winning._replace(pawns=(1 << 15, 1 << 19), walls_left=(1, 0))
    win_root, block_root = search.run([winning, losing])
    assert strongest_action(win_root) == 0
    assert win_root.mean_value > 0.5
    blocked = apply_action(SPEC, losing, strongest_action(block_root))
    assert distances_to_goal(SPEC, blocked)[1] > 1


def test_batched_search_equals_searching_one_position_at_a_time() -> None:
    """Checks that games sharing a batch cannot influence each other."""
    net = PolicyValueNet(NetConfig(channels=8, blocks=1))
    states = random_openings(SPEC, 5, seed=3)
    config = SearchConfig(simulations=40)
    together = BatchedSearch(SPEC, net.evaluate, config).run(states)
    for state, root in zip(states, together):
        alone = BatchedSearch(SPEC, net.evaluate, config).run([state])[0]
        np.testing.assert_array_equal(alone.visits, root.visits)
        assert root.visits.sum() == 40


def plain_minimax(player: LookaheadPlayer, state: QuoridorState, depth: int) -> float:
    """Scores a position by checking every line, without any pruning."""
    if depth == 0 or state.winner != NO_WINNER:
        return player.evaluate(state)
    children = (apply_action(SPEC, state, action) for action in legal_actions(SPEC, state))
    return max(-plain_minimax(player, child, depth - 1) for child in children)


def test_lookahead_pruning_never_changes_the_best_score() -> None:
    """Compares the look-ahead bot's choice with an exhaustive search."""
    player = LookaheadPlayer(SPEC, depth=2, seed=1)
    for state in random_openings(SPEC, 12, seed=8, plies=7):
        chosen = apply_action(SPEC, state, player.choose([state])[0])
        assert -plain_minimax(player, chosen, 1) == plain_minimax(player, state, 2)


def test_matches_swap_seats_and_count_every_game() -> None:
    """Checks distinct openings and that results mirror when players change places."""
    openings = random_openings(SPEC, 15, seed=2)
    assert len(set(openings)) == 15
    strong = play_match(SPEC, LookaheadPlayer(SPEC, 1), RandomPlayer(SPEC, 1), openings)
    weak = play_match(SPEC, RandomPlayer(SPEC, 1), LookaheadPlayer(SPEC, 1), openings)
    assert strong.games == weak.games == 30
    assert strong.score > 0.9 and weak.score < 0.1


def test_wilson_interval_and_elo_match_known_values() -> None:
    """Checks the statistics against hand-computed reference numbers."""
    low, high = MatchResult(wins=50, losses=50).interval()
    assert (low, high) == pytest.approx((0.4038, 0.5962), abs=1e-3)
    results = {("a", "b"): MatchResult(7500, 2500), ("b", "c"): MatchResult(7500, 2500)}
    ratings = fit_elo(["a", "b", "c"], results, anchor="c")
    assert ratings["c"] == 0.0
    assert ratings["b"] == pytest.approx(190.8, abs=1.0)
    assert ratings["a"] == pytest.approx(381.7, abs=2.0)
