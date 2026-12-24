"""Live game controller: who sits where, whose turn it is and what the AI thinks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from src.ai.mcts import BatchedSearch, SearchConfig, SearchNode
from src.ai.players import LookaheadPlayer, strongest_action
from src.ai.policy_value_net import PolicyValueNet
from src.ai.trainer import STAGES
from src.sim.board import DRAW, NO_WINNER, BoardSpec, QuoridorState
from src.sim.rules import apply_action, legal_actions


HUMAN, LOOKAHEAD, CHAMPION = "You", "Look-ahead bot", "Champion"
OPPONENTS: tuple[str, ...] = (HUMAN, LOOKAHEAD, CHAMPION)
BOT_DEPTH: int = 3
VARIED_PLIES: int = 3


class GameSession:
    """Runs games between the selected AI stage and a human, a bot or the champion."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        simulations: int = 200,
        opponent: str = HUMAN,
        seed: int | None = None,
    ) -> None:
        """Loads the champion and starts the first game.

        Args:
            checkpoint_dir: Folder holding the four stage checkpoints.
            simulations: Search effort per AI move.
            opponent: One of OPPONENTS.
            seed: Seed for the varied openings of games without a human.
        """
        self.folder = Path(checkpoint_dir)
        self.simulations = simulations
        self.opponent = opponent
        self._rng = np.random.default_rng(seed)
        self.stage = 4
        self.stage_search, self.spec = self._load_search(4)
        self._champion_search = self.stage_search
        self._bot = LookaheadPlayer(self.spec, BOT_DEPTH, seed=1)
        self.ai_seat = 1
        self.points = {"ai": 0.0, "opponent": 0.0}
        self.new_game()

    def _load_search(self, stage: int) -> tuple[BatchedSearch, BoardSpec]:
        """Builds a tree search around one stage checkpoint."""
        net, _ = PolicyValueNet.load(self.folder / STAGES[stage][0])
        spec = net.config.spec
        return BatchedSearch(spec, net.evaluate, SearchConfig(self.simulations)), spec

    def new_game(self) -> None:
        """Resets the board and the AI's displayed thoughts."""
        self.state: QuoridorState = self.spec.initial_state()
        self.last_action: int | None = None
        self.shares: dict[int, float] = {}
        self.win_chance = 0.5

    def set_stage(self, stage: int) -> None:
        """Switches the AI to another training stage and restarts the match.

        Args:
            stage: Stage number from 1 to 4.
        """
        self.stage = stage
        self.stage_search, _ = self._load_search(stage)
        self._reset_match()

    def next_opponent(self) -> None:
        """Switches to the next kind of opponent and restarts the match."""
        self.opponent = OPPONENTS[(OPPONENTS.index(self.opponent) + 1) % len(OPPONENTS)]
        self._reset_match()

    def swap_seats(self) -> None:
        """Lets the other side move first and starts a new game."""
        self.ai_seat = 1 - self.ai_seat
        self.new_game()

    def _reset_match(self) -> None:
        """Clears the score and starts a new game."""
        self.points = {"ai": 0.0, "opponent": 0.0}
        self.new_game()

    @property
    def finished(self) -> bool:
        """Tells whether the current game is over."""
        return self.state.winner != NO_WINNER

    @property
    def human_to_move(self) -> bool:
        """Tells whether the game waits for a mouse click."""
        own_turn = self.state.to_move != self.ai_seat
        return self.opponent == HUMAN and own_turn and not self.finished

    @property
    def status(self) -> str:
        """Describes the situation in a few words."""
        if self.state.winner == DRAW:
            return "Draw by move limit"
        if self.finished:
            if self.state.winner == self.ai_seat:
                return "The AI wins"
            return "You win!" if self.opponent == HUMAN else f"{self.opponent} wins"
        if self.human_to_move:
            return "Your turn"
        return "AI to move" if self.state.to_move == self.ai_seat else f"{self.opponent} to move"

    def legal(self) -> set[int]:
        """Returns the legal actions of the current position, or nothing after the end."""
        return set() if self.finished else set(legal_actions(self.spec, self.state))

    def play(self, action: int) -> bool:
        """Plays an action if it is legal and updates the score when the game ends.

        Args:
            action: Action index.

        Returns:
            True when the action was played.
        """
        if action not in self.legal():
            return False
        self.state = apply_action(self.spec, self.state, action)
        self.last_action = action
        if self.state.winner == DRAW:
            self.points = {side: value + 0.5 for side, value in self.points.items()}
        elif self.finished:
            self.points["ai" if self.state.winner == self.ai_seat else "opponent"] += 1.0
        return True

    def advance(self) -> None:
        """Plays one computer move, if it is a computer's turn."""
        if self.finished or self.human_to_move:
            return
        if self.state.to_move == self.ai_seat:
            root = self.stage_search.run([self.state])[0]
            self._remember_thoughts(root)
            self.play(self._choose(root))
        elif self.opponent == CHAMPION:
            self.play(self._choose(self._champion_search.run([self.state])[0]))
        else:
            self.play(self._bot.choose([self.state])[0])

    def _remember_thoughts(self, root: SearchNode) -> None:
        """Stores visit shares and the expected result for display."""
        total = float(root.visits.sum())
        self.shares = {
            int(action): float(visits) / total
            for action, visits in zip(root.actions, root.visits)
            if visits > 0
        }
        self.win_chance = 0.5 * (root.mean_value + 1.0)

    def _choose(self, root: SearchNode) -> int:
        """Plays the best action, but varies the opening when no human takes part."""
        if self.opponent == HUMAN or self.state.ply >= VARIED_PLIES:
            return strongest_action(root)
        shares = root.visits.astype(np.float64)
        return int(self._rng.choice(root.actions, p=shares / shares.sum()))
