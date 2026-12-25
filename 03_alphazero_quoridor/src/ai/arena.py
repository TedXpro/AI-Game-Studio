"""Fair matches: every random opening is played twice with the seats swapped."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math

import numpy as np

from src.ai.players import Player
from src.sim.board import DRAW, NO_WINNER, BoardSpec, QuoridorState
from src.sim.rules import apply_action, legal_actions


@dataclass(frozen=True)
class MatchResult:
    """Wins, losses and draws from the first player's point of view."""

    wins: int = 0
    losses: int = 0
    draws: int = 0

    def __add__(self, other: MatchResult) -> MatchResult:
        """Combines the results of two matches."""
        return MatchResult(
            self.wins + other.wins, self.losses + other.losses, self.draws + other.draws
        )

    @property
    def games(self) -> int:
        """Total number of games."""
        return self.wins + self.losses + self.draws

    @property
    def score(self) -> float:
        """Share of points won, where a draw counts as half a point."""
        return (self.wins + 0.5 * self.draws) / max(1, self.games)

    def interval(self, z: float = 1.96) -> tuple[float, float]:
        """Returns the 95% Wilson interval of the score.

        Args:
            z: Normal quantile of the wanted confidence.

        Returns:
            Lower and upper bound between 0 and 1.
        """
        n = max(1, self.games)
        centre = self.score + z * z / (2 * n)
        spread = z * math.sqrt(self.score * (1 - self.score) / n + z * z / (4 * n * n))
        scale = 1 + z * z / n
        return max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale)


def random_openings(
    spec: BoardSpec, count: int, seed: int, plies: int = 2
) -> list[QuoridorState]:
    """Creates different starting positions by playing a few random moves.

    Args:
        spec: Board tables.
        count: Number of distinct positions.
        seed: Seed for the random moves.
        plies: Random moves per opening.

    Returns:
        Distinct unfinished positions.
    """
    rng = np.random.default_rng(seed)
    openings: dict[QuoridorState, None] = {}
    while len(openings) < count:
        state = spec.initial_state()
        for _ in range(plies):
            state = apply_action(spec, state, int(rng.choice(legal_actions(spec, state))))
        if state.winner == NO_WINNER:
            openings[state] = None
    return list(openings)


def play_games(
    spec: BoardSpec, player: Player, opponent: Player, openings: Sequence[QuoridorState]
) -> list[QuoridorState]:
    """Plays every opening twice, once from each seat, advancing all games together.

    Args:
        spec: Board tables.
        player: Moves in seat 0 of every even game and in seat 1 of every odd game.
        opponent: Opposing player.
        openings: Starting positions.

    Returns:
        Final states, two per opening.
    """
    states = [state for state in openings for _ in range(2)]
    while any(state.winner == NO_WINNER for state in states):
        for mover, own_turn in ((player, True), (opponent, False)):
            waiting = [
                i
                for i, state in enumerate(states)
                if state.winner == NO_WINNER and (state.to_move == i % 2) == own_turn
            ]
            if not waiting:
                continue
            for i, action in zip(waiting, mover.choose([states[i] for i in waiting])):
                states[i] = apply_action(spec, states[i], action)
    return states


def play_match(
    spec: BoardSpec, player: Player, opponent: Player, openings: Sequence[QuoridorState]
) -> MatchResult:
    """Plays every opening from both seats and counts the results.

    Args:
        spec: Board tables.
        player: Player whose results are reported.
        opponent: Opposing player.
        openings: Starting positions.

    Returns:
        Result from the point of view of `player`.
    """
    return count_results(list(enumerate(play_games(spec, player, opponent, openings))))


def count_results(games: Sequence[tuple[int, QuoridorState]]) -> MatchResult:
    """Counts the results of numbered games from `play_games`.

    Args:
        games: Game numbers with their final states.

    Returns:
        Result from the point of view of the first player.
    """
    wins = sum(state.winner == number % 2 for number, state in games)
    draws = sum(state.winner == DRAW for _, state in games)
    return MatchResult(wins, len(games) - wins - draws, draws)
