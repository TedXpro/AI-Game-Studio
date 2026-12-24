"""PUCT Monte Carlo tree search that evaluates many games in one network batch."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from src.sim.board import DRAW, NO_WINNER, BoardSpec, QuoridorState
from src.sim.encoding import StateEncoder
from src.sim.rules import apply_action, legal_actions


Evaluator = Callable[[NDArray[np.float32]], tuple[NDArray[np.float32], NDArray[np.float32]]]
Evaluation = tuple[NDArray[np.int64], NDArray[np.float32], float]
MEMORY_LIMIT: int = 100_000


@dataclass(frozen=True)
class SearchConfig:
    """Tree search settings."""

    simulations: int = 100
    exploration: float = 1.6
    unvisited_penalty: float = 0.2
    noise_share: float = 0.25
    noise_alpha: float = 0.35


class SearchNode:
    """Position in the search tree with statistics for each legal action."""

    __slots__ = ("state", "actions", "priors", "visits", "totals", "children", "value")

    def __init__(
        self,
        state: QuoridorState,
        actions: NDArray[np.int64],
        priors: NDArray[np.float32],
        value: float,
    ) -> None:
        """Creates an unexplored node.

        Args:
            state: Position of this node.
            actions: Legal actions, empty when the game is over.
            priors: Network probability of each legal action.
            value: Expected result for the player to move, from -1 to 1.
        """
        self.state = state
        self.actions = actions
        self.priors = priors
        self.value = value
        self.visits = np.zeros(len(actions), dtype=np.float32)
        self.totals = np.zeros(len(actions), dtype=np.float32)
        self.children: list[SearchNode | None] = [None] * len(actions)

    @property
    def mean_value(self) -> float:
        """Average result found by the search for the player to move."""
        count = float(self.visits.sum())
        return (self.value + float(self.totals.sum())) / (1.0 + count)

    def best_index(self, config: SearchConfig) -> int:
        """Picks the action with the highest PUCT score.

        Args:
            config: Exploration settings.

        Returns:
            Index into `actions`.
        """
        count = float(self.visits.sum())
        baseline = (self.value + float(self.totals.sum())) / (1.0 + count)
        tried = self.visits > 0
        quality = np.full(len(self.visits), baseline - config.unvisited_penalty, np.float32)
        np.divide(self.totals, self.visits, out=quality, where=tried)
        scale = config.exploration * (count + 1.0) ** 0.5
        return int(np.argmax(quality + scale * self.priors / (1.0 + self.visits)))


class BatchedSearch:
    """Searches several independent positions together to fill network batches."""

    def __init__(
        self,
        spec: BoardSpec,
        evaluator: Evaluator,
        config: SearchConfig | None = None,
        seed: int = 0,
    ) -> None:
        """Prepares a search.

        Args:
            spec: Board tables.
            evaluator: Function returning move logits and values for encoded positions.
            config: Search settings; uses defaults when None.
            seed: Seed for the root exploration noise.
        """
        self.spec = spec
        self.evaluator = evaluator
        self.config = config if config is not None else SearchConfig()
        self.encoder = StateEncoder(spec)
        self._rng = np.random.default_rng(seed)
        self._views = (np.arange(spec.action_dim), self.encoder.turned_actions)
        self._known: dict[QuoridorState, Evaluation] = {}

    def run(self, states: Sequence[QuoridorState], explore: bool = False) -> list[SearchNode]:
        """Searches every position for the configured number of simulations.

        Args:
            states: Unfinished positions.
            explore: Adds random noise to the root priors, for self-play variety.

        Returns:
            One root node per position, holding visit counts and values.
        """
        roots = self._expand(states)
        if explore:
            for root in roots:
                self._add_noise(root)
        for _ in range(self.config.simulations):
            self._simulate(roots)
        return roots

    def _add_noise(self, root: SearchNode) -> None:
        """Blends Dirichlet noise into the root priors."""
        share = self.config.noise_share
        noise = self._rng.dirichlet(np.full(len(root.actions), self.config.noise_alpha))
        root.priors = ((1.0 - share) * root.priors + share * noise).astype(np.float32)

    def _simulate(self, roots: Sequence[SearchNode]) -> None:
        """Runs one simulation per root, evaluating all new leaves in a single batch."""
        waiting: list[tuple[list[tuple[SearchNode, int]], QuoridorState]] = []
        for root in roots:
            path, leaf_state = self._descend(root)
            if leaf_state is None:
                node, index = path[-1]
                self._back_up(path, node.children[index].value)
            else:
                waiting.append((path, leaf_state))
        if not waiting:
            return
        for (path, _), leaf in zip(waiting, self._expand([state for _, state in waiting])):
            node, index = path[-1]
            node.children[index] = leaf
            self._back_up(path, leaf.value)

    def _descend(
        self, root: SearchNode
    ) -> tuple[list[tuple[SearchNode, int]], QuoridorState | None]:
        """Follows PUCT choices down to an unexplored action or a finished game.

        Args:
            root: Node to start from.

        Returns:
            Visited (node, action index) pairs and the new position to evaluate, or None
            when the path ends in a finished game.
        """
        path: list[tuple[SearchNode, int]] = []
        node = root
        while True:
            index = node.best_index(self.config)
            path.append((node, index))
            child = node.children[index]
            if child is None:
                state = apply_action(self.spec, node.state, int(node.actions[index]))
                if state.winner == NO_WINNER:
                    return path, state
                child = _finished_node(state)
                node.children[index] = child
            if len(child.actions) == 0:
                return path, None
            node = child

    def _expand(self, states: Sequence[QuoridorState]) -> list[SearchNode]:
        """Wraps positions in nodes, asking the network only about unknown ones."""
        fresh = [state for state in dict.fromkeys(states) if state not in self._known]
        evaluations = self._evaluate(fresh) if fresh else {}
        nodes = [
            SearchNode(state, *(evaluations.get(state) or self._known[state])) for state in states
        ]
        if len(self._known) > MEMORY_LIMIT:
            self._known.clear()
        self._known.update(evaluations)
        return nodes

    def _evaluate(self, states: Sequence[QuoridorState]) -> dict[QuoridorState, Evaluation]:
        """Computes legal actions, their probabilities and the value of new positions."""
        logits, values = self.evaluator(self.encoder.encode(states))
        evaluations: dict[QuoridorState, Evaluation] = {}
        for row, state in enumerate(states):
            actions = np.array(legal_actions(self.spec, state), dtype=np.int64)
            scores = logits[row, self._views[state.to_move][actions]]
            weights = np.exp(scores - scores.max())
            evaluations[state] = (actions, weights / weights.sum(), float(values[row]))
        return evaluations

    @staticmethod
    def _back_up(path: Sequence[tuple[SearchNode, int]], value: float) -> None:
        """Adds a leaf value along the path, switching sides at every step."""
        for node, index in reversed(path):
            value = -value
            node.visits[index] += 1.0
            node.totals[index] += value


def _finished_node(state: QuoridorState) -> SearchNode:
    """Wraps a finished game; the player to move has lost unless it was a draw."""
    empty = np.empty(0, dtype=np.int64)
    value = 0.0 if state.winner == DRAW else -1.0
    return SearchNode(state, empty, np.empty(0, dtype=np.float32), value)
