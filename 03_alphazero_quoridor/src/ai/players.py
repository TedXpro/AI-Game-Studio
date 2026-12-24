"""Players that choose moves: random, hand-written, look-ahead search and AlphaZero."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from src.ai.mcts import BatchedSearch, SearchConfig, SearchNode
from src.ai.policy_value_net import PolicyValueNet
from src.sim.board import DRAW, NO_WINNER, BoardSpec, QuoridorState
from src.sim.rules import apply_action, distances_to_goal, legal_actions


WIN_SCORE: float = 1000.0
WALL_WORTH: float = 0.4
LOOKAHEAD_PREFIX: str = "lookahead"


class Player(Protocol):
    """Anything that can choose one action for each of several positions."""

    def choose(self, states: Sequence[QuoridorState]) -> list[int]:
        """Returns one legal action per unfinished position."""
        ...


class RandomPlayer:
    """Plays uniformly random legal actions."""

    def __init__(self, spec: BoardSpec, seed: int = 0) -> None:
        """Creates the player.

        Args:
            spec: Board tables.
            seed: Seed for the action choices.
        """
        self.spec = spec
        self._rng = np.random.default_rng(seed)

    def choose(self, states: Sequence[QuoridorState]) -> list[int]:
        """Returns one random legal action per position."""
        return [int(self._rng.choice(legal_actions(self.spec, state))) for state in states]


class LookaheadPlayer:
    """Hand-written opponent: alpha-beta search over the difference in path lengths."""

    def __init__(self, spec: BoardSpec, depth: int = 1, seed: int = 0) -> None:
        """Creates the player.

        Args:
            spec: Board tables.
            depth: Number of moves to look ahead.
            seed: Seed for choosing between equally good actions.
        """
        self.spec = spec
        self.depth = depth
        self._rng = np.random.default_rng(seed)

    def choose(self, states: Sequence[QuoridorState]) -> list[int]:
        """Returns the best action found for each position."""
        return [self._best_action(state) for state in states]

    def evaluate(self, state: QuoridorState) -> float:
        """Scores a position for the player to move by path lengths and walls in hand.

        Args:
            state: Position to score.

        Returns:
            Positive numbers when the player to move is ahead.
        """
        if state.winner == DRAW:
            return 0.0
        if state.winner != NO_WINNER:
            return state.ply - WIN_SCORE
        me = state.to_move
        distances = distances_to_goal(self.spec, state)
        walls = state.walls_left[me] - state.walls_left[1 - me]
        return distances[1 - me] - distances[me] + 0.5 + WALL_WORTH * walls

    def _best_action(self, state: QuoridorState) -> int:
        """Searches all actions, breaking ties at random."""
        actions = legal_actions(self.spec, state)
        self._rng.shuffle(actions)
        actions.sort(key=self.spec.is_wall)
        best_action, best_score = actions[0], -float("inf")
        for action in actions:
            child = apply_action(self.spec, state, action)
            score = -self._negamax(child, self.depth - 1, -float("inf"), -best_score)
            if score > best_score:
                best_action, best_score = action, score
        return best_action

    def _negamax(self, state: QuoridorState, depth: int, alpha: float, beta: float) -> float:
        """Returns the score for the player to move, skipping lines that cannot matter."""
        if depth == 0 or state.winner != NO_WINNER:
            return self.evaluate(state)
        best = -float("inf")
        for action in legal_actions(self.spec, state):
            child = apply_action(self.spec, state, action)
            best = max(best, -self._negamax(child, depth - 1, -beta, -max(alpha, best)))
            if best >= beta:
                break
        return best


class AlphaZeroPlayer:
    """Plays the action the network-guided tree search visited most."""

    def __init__(
        self, spec: BoardSpec, net: PolicyValueNet, simulations: int = 100, seed: int = 0
    ) -> None:
        """Creates the player.

        Args:
            spec: Board tables.
            net: Trained network.
            simulations: Simulations per move; 0 plays the network's first instinct.
            seed: Seed passed to the search.
        """
        self.search = BatchedSearch(
            spec, net.evaluate, SearchConfig(simulations=simulations), seed
        )

    def choose(self, states: Sequence[QuoridorState]) -> list[int]:
        """Returns the most visited action for each position."""
        return [strongest_action(root) for root in self.search.run(states)]


def strongest_action(root: SearchNode) -> int:
    """Returns the most visited action, using network priors to break ties.

    Args:
        root: Searched position.

    Returns:
        Action index.
    """
    return int(root.actions[np.argmax(root.visits + root.priors)])


def build_player(name: str, spec: BoardSpec, simulations: int = 100, seed: int = 0) -> Player:
    """Creates a player from a short name or a checkpoint path.

    Args:
        name: "random", "lookaheadN" for a depth of N, or a path to a .pt checkpoint.
        spec: Board tables.
        simulations: Simulations per move for checkpoint players.
        seed: Seed for the player's own randomness.

    Returns:
        Ready-to-use player.
    """
    if name == "random":
        return RandomPlayer(spec, seed)
    if name.startswith(LOOKAHEAD_PREFIX):
        return LookaheadPlayer(spec, int(name.removeprefix(LOOKAHEAD_PREFIX)), seed)
    net, _ = PolicyValueNet.load(Path(name))
    return AlphaZeroPlayer(spec, net, simulations, seed)
