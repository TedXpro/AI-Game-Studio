"""AlphaZero training loop: self-play, learning, gating and progress logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import time

import torch

from src.ai.learner import Learner, ReplayWindow
from src.ai.policy_value_net import NetConfig, PolicyValueNet
from src.ai.progress import PROGRESS_FILENAME, load_progress, save_progress
from src.ai.self_play import GameRecords, SelfPlayConfig
from src.ai.workers import WorkerPool
from src.sim.board import DRAW


STAGES: dict[int, tuple[str, str]] = {
    1: ("milestone_1_untrained.pt", "STAGE 1: UNTRAINED"),
    2: ("milestone_2_novice.pt", "STAGE 2: NOVICE"),
    3: ("milestone_3_skilled.pt", "STAGE 3: SKILLED"),
    4: ("best_quoridor.pt", "STAGE 4: CHAMPION"),
}
HISTORY_FILENAME: str = "training_history.json"
CANDIDATE_FILENAME: str = "candidate.pt"


@dataclass(frozen=True)
class TrainConfig:
    """Size of the training run and of its regular strength checks."""

    iterations: int = 100
    games_per_iteration: int = 280
    window_iterations: int = 12
    steps_per_iteration: int = 300
    batch_size: int = 256
    learning_rate: float = 2e-3
    final_learning_rate: float = 2e-4
    weight_decay: float = 1e-4
    gate_score: float = 0.55
    reference: str = "lookahead2"
    match_openings: int = 30
    novice_iteration: int = 4
    skilled_iteration: int = 12
    train_threads: int = 6
    seed: int = 42


@dataclass
class TrainingHistory:
    """One entry per training iteration, saved after every iteration."""

    games: list[int] = field(default_factory=list)
    positions: list[int] = field(default_factory=list)
    policy_loss: list[float] = field(default_factory=list)
    value_loss: list[float] = field(default_factory=list)
    mean_length: list[float] = field(default_factory=list)
    first_player_wins: list[float] = field(default_factory=list)
    draws: list[float] = field(default_factory=list)
    gate_score: list[float] = field(default_factory=list)
    promoted: list[bool] = field(default_factory=list)
    reference_score: list[float] = field(default_factory=list)
    minutes: list[float] = field(default_factory=list)

    def save_json(self, path: str | Path) -> None:
        """Writes all metrics to a JSON file."""
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load_json(cls, path: str | Path) -> TrainingHistory:
        """Restores metrics from a JSON file."""
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def add_games(self, records: GameRecords) -> None:
        """Appends the summary numbers of one block of self-play games."""
        count = len(records.winners)
        self.games.append(count + (self.games[-1] if self.games else 0))
        self.positions.append(len(records.values))
        self.mean_length.append(round(sum(records.lengths) / count, 2))
        self.first_player_wins.append(round(records.winners.count(0) / count, 4))
        self.draws.append(round(records.winners.count(DRAW) / count, 4))


class SelfPlayTrainer:
    """Improves a champion network by repeatedly learning from its own games."""

    def __init__(
        self,
        checkpoint_dir: str | Path,
        config: TrainConfig | None = None,
        net_config: NetConfig | None = None,
        play_config: SelfPlayConfig | None = None,
        resume: bool = False,
    ) -> None:
        """Creates an untrained champion, or continues an interrupted run.

        Args:
            checkpoint_dir: Folder for stage checkpoints and the training history.
            config: Training schedule; uses defaults when None.
            net_config: Network size; uses defaults when None.
            play_config: Self-play search settings; uses defaults when None.
            resume: Continues from the progress file in the folder, if there is one.
        """
        self.config = config if config is not None else TrainConfig()
        self.play_config = play_config if play_config is not None else SelfPlayConfig()
        self.folder = Path(checkpoint_dir)
        self.champion_path = self.folder / STAGES[4][0]
        self.candidate_path = self.folder / CANDIDATE_FILENAME
        self.history = TrainingHistory()
        torch.manual_seed(self.config.seed)
        self.net = PolicyValueNet(net_config)
        self.learner = Learner(
            self.net, self.config.learning_rate, self.config.weight_decay, self.config.seed
        )
        self.window = ReplayWindow(self.config.window_iterations)
        if resume and (self.folder / PROGRESS_FILENAME).exists():
            finished = load_progress(self.folder, self.learner, self.window, self.champion_path)
            self.history = TrainingHistory(**finished)
        else:
            self.net.save(self.folder / STAGES[1][0])
            self.net.save(self.champion_path)

    def run(self, pool: WorkerPool) -> TrainingHistory:
        """Runs every iteration of the schedule.

        Args:
            pool: Worker processes for games.

        Returns:
            Metrics of all iterations.
        """
        torch.set_num_threads(self.config.train_threads)
        finished = len(self.history.minutes)
        earlier = 60 * self.history.minutes[-1] if finished else 0.0
        started = time.perf_counter() - earlier
        for iteration in range(finished + 1, self.config.iterations + 1):
            self._iterate(pool, iteration)
            self.history.minutes.append(round((time.perf_counter() - started) / 60, 2))
            self.history.save_json(self.folder / HISTORY_FILENAME)
            save_progress(
                self.folder, self.learner, self.window, self.champion_path, self.history
            )
            print(self._progress_line(iteration), flush=True)
        self.candidate_path.unlink(missing_ok=True)
        (self.folder / PROGRESS_FILENAME).unlink(missing_ok=True)
        return self.history

    def _iterate(self, pool: WorkerPool, iteration: int) -> None:
        """Plays games, trains the candidate and promotes it when it beats the champion."""
        config = self.config
        seed = config.seed + 100_000 * iteration
        records = pool.self_play(
            self.champion_path, config.games_per_iteration, self.play_config, seed
        )
        self.window.add(records)
        self.history.add_games(records)

        self.learner.set_learning_rate(self._learning_rate(iteration))
        losses = self.learner.train(
            self.window.joined(), config.steps_per_iteration, config.batch_size
        )
        self.history.policy_loss.append(round(losses[0], 4))
        self.history.value_loss.append(round(losses[1], 4))
        self.net.save(self.candidate_path, iteration)
        for stage, wanted in ((2, config.novice_iteration), (3, config.skilled_iteration)):
            if iteration == wanted:
                self.net.save(self.folder / STAGES[stage][0], iteration)

        candidate = str(self.candidate_path)
        gate, reference = pool.matches(
            self.net.config.spec,
            [(candidate, str(self.champion_path)), (candidate, config.reference)],
            config.match_openings,
            self.play_config.simulations,
            seed,
        )
        self.history.gate_score.append(round(gate.score, 4))
        self.history.promoted.append(gate.score >= config.gate_score)
        self.history.reference_score.append(round(reference.score, 4))
        if self.history.promoted[-1]:
            self.net.save(self.champion_path, iteration)

    def _learning_rate(self, iteration: int) -> float:
        """Lowers the learning rate along a cosine curve."""
        config = self.config
        progress = (iteration - 1) / max(1, config.iterations - 1)
        share = 0.5 * (1.0 + math.cos(math.pi * progress))
        drop = config.learning_rate - config.final_learning_rate
        return config.final_learning_rate + drop * share

    def _progress_line(self, iteration: int) -> str:
        """Formats the newest metrics for the console."""
        h = self.history
        return (
            f"Iter {iteration:3d}/{self.config.iterations} | games {h.games[-1]:5d} | "
            f"length {h.mean_length[-1]:4.1f} | first wins {h.first_player_wins[-1]:4.0%} | "
            f"loss p {h.policy_loss[-1]:.3f} v {h.value_loss[-1]:.3f} | "
            f"vs champion {h.gate_score[-1]:4.0%}{' promoted' if h.promoted[-1] else '':9s} | "
            f"vs {self.config.reference} {h.reference_score[-1]:4.0%} | {h.minutes[-1]:5.1f} min"
        )
