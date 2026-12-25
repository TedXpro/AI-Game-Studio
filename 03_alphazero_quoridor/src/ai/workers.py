"""Runs self-play and matches in parallel processes with results independent of timing."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import TracebackType

import torch

from src.ai.arena import MatchResult, play_match, random_openings
from src.ai.players import build_player
from src.ai.policy_value_net import PolicyValueNet
from src.ai.self_play import GameRecords, SelfPlayConfig, SelfPlayer
from src.sim.board import BoardSpec


GAMES_PER_JOB: int = 40
OPENINGS_PER_JOB: int = 10


def _limit_threads() -> None:
    """Keeps each worker on one CPU core."""
    torch.set_num_threads(1)


def _self_play_job(checkpoint: str, games: int, config: SelfPlayConfig, seed: int) -> GameRecords:
    """Loads a checkpoint and plays one block of self-play games."""
    net, _ = PolicyValueNet.load(checkpoint)
    return SelfPlayer(net, config, seed).play(games)


def _match_job(
    spec: BoardSpec, names: tuple[str, str], simulations: int, seed: int, block: tuple[int, int]
) -> MatchResult:
    """Plays one block of openings between two named players."""
    start, stop = block
    openings = random_openings(spec, stop, seed)[start:stop]
    player = build_player(names[0], spec, simulations, seed + start)
    opponent = build_player(names[1], spec, simulations, seed + start + 1)
    return play_match(spec, player, opponent, openings)


class WorkerPool:
    """Process pool splitting work into fixed blocks, so results do not depend on its size."""

    def __init__(self, workers: int = 6) -> None:
        """Starts the worker processes.

        Args:
            workers: Number of processes.
        """
        self._pool = ProcessPoolExecutor(max_workers=workers, initializer=_limit_threads)

    def __enter__(self) -> WorkerPool:
        """Enters a context that stops the workers at the end."""
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        trace: TracebackType | None,
    ) -> None:
        """Stops the workers."""
        self._pool.shutdown()

    def self_play(
        self, checkpoint: str | Path, games: int, config: SelfPlayConfig, seed: int
    ) -> GameRecords:
        """Generates self-play games with a saved network.

        Args:
            checkpoint: Network file.
            games: Total number of games.
            config: Search effort and randomness.
            seed: Base seed; every block gets its own.

        Returns:
            Combined training examples.
        """
        jobs = [
            self._pool.submit(
                _self_play_job, str(checkpoint), min(GAMES_PER_JOB, games - start), config,
                seed + 2 * start,
            )
            for start in range(0, games, GAMES_PER_JOB)
        ]
        return GameRecords.merge([job.result() for job in jobs])

    def matches(
        self,
        spec: BoardSpec,
        pairs: Sequence[tuple[str, str]],
        openings: int,
        simulations: int,
        seed: int,
    ) -> list[MatchResult]:
        """Plays several matches side by side, all from the same openings.

        Args:
            spec: Board tables.
            pairs: Names of both players in each match.
            openings: Openings per match; each one is played from both seats.
            simulations: Simulations per move for network players.
            seed: Seed of the openings and players.

        Returns:
            One result per pair, from the first player's point of view.
        """
        blocks = [
            (start, min(start + OPENINGS_PER_JOB, openings))
            for start in range(0, openings, OPENINGS_PER_JOB)
        ]
        jobs = [
            [self._pool.submit(_match_job, spec, pair, simulations, seed, b) for b in blocks]
            for pair in pairs
        ]
        return [sum((job.result() for job in row), MatchResult()) for row in jobs]
