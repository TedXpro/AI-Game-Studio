"""Generates training examples by letting the network play against itself."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from src.ai.mcts import BatchedSearch, SearchConfig, SearchNode
from src.ai.policy_value_net import PolicyValueNet
from src.sim.board import DRAW, NO_WINNER, BoardSpec, QuoridorState
from src.sim.rules import apply_action


@dataclass(frozen=True)
class SelfPlayConfig:
    """Search effort and randomness of self-play games."""

    simulations: int = 100
    parallel_games: int = 40
    sampling_plies: int = 8


@dataclass
class GameRecords:
    """Training examples plus summary numbers of the games they came from."""

    planes: NDArray[np.float16]
    policies: NDArray[np.float16]
    values: NDArray[np.float16]
    lengths: list[int]
    winners: list[int]

    @classmethod
    def merge(cls, parts: Sequence[GameRecords]) -> GameRecords:
        """Joins the records of several workers."""
        return cls(
            np.concatenate([part.planes for part in parts]),
            np.concatenate([part.policies for part in parts]),
            np.concatenate([part.values for part in parts]),
            [length for part in parts for length in part.lengths],
            [winner for part in parts for winner in part.winners],
        )


@dataclass
class _LiveGame:
    """A running game with its visited positions and search results."""

    state: QuoridorState
    history: list[tuple[QuoridorState, NDArray[np.float32]]] = field(default_factory=list)


class SelfPlayer:
    """Plays many games at once and records what the search preferred in each position."""

    def __init__(self, net: PolicyValueNet, config: SelfPlayConfig, seed: int) -> None:
        """Prepares self-play.

        Args:
            net: Network guiding both sides.
            config: Search effort and randomness.
            seed: Seed for move sampling and exploration noise.
        """
        self.spec: BoardSpec = net.config.spec
        self.config = config
        search_config = SearchConfig(simulations=config.simulations)
        self.search = BatchedSearch(self.spec, net.evaluate, search_config, seed)
        self._rng = np.random.default_rng(seed + 1)

    def play(self, games: int) -> GameRecords:
        """Plays the requested number of games to the end.

        Args:
            games: Number of games.

        Returns:
            Training examples and game statistics.
        """
        finished: list[_LiveGame] = []
        live: list[_LiveGame] = []
        started = 0
        while len(finished) < games:
            while len(live) < self.config.parallel_games and started < games:
                live.append(_LiveGame(self.spec.initial_state()))
                started += 1
            roots = self.search.run([game.state for game in live], explore=True)
            for game, root in zip(live, roots):
                game.history.append((game.state, self._visit_policy(root)))
                game.state = apply_action(self.spec, game.state, self._pick_action(root))
            finished += [game for game in live if game.state.winner != NO_WINNER]
            live = [game for game in live if game.state.winner == NO_WINNER]
        return self._to_records(finished)

    def _visit_policy(self, root: SearchNode) -> NDArray[np.float32]:
        """Spreads visit shares over the action space as seen by the player to move."""
        policy = np.zeros(self.spec.action_dim, dtype=np.float32)
        actions = root.actions
        if root.state.to_move == 1:
            actions = self.search.encoder.turned_actions[actions]
        policy[actions] = root.visits / root.visits.sum()
        return policy

    def _pick_action(self, root: SearchNode) -> int:
        """Samples early moves by visit count and plays the most visited move later."""
        if root.state.ply >= self.config.sampling_plies:
            return int(root.actions[np.argmax(root.visits)])
        shares = root.visits.astype(np.float64)
        return int(self._rng.choice(root.actions, p=shares / shares.sum()))

    def _to_records(self, games: Sequence[_LiveGame]) -> GameRecords:
        """Labels every visited position with the final result for its player to move."""
        states: list[QuoridorState] = []
        policies: list[NDArray[np.float32]] = []
        values: list[float] = []
        for game in games:
            winner = game.state.winner
            for state, policy in game.history:
                states.append(state)
                policies.append(policy)
                values.append(0.0 if winner == DRAW else 2.0 * (winner == state.to_move) - 1.0)
        return GameRecords(
            self.search.encoder.encode(states).astype(np.float16),
            np.stack(policies).astype(np.float16),
            np.array(values, dtype=np.float16),
            [game.state.ply for game in games],
            [game.state.winner for game in games],
        )
