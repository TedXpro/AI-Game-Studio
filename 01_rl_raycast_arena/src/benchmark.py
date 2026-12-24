"""Reproducible benchmark comparing every pilot on the same unseen arenas."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import os
from pathlib import Path
import numpy as np
from numpy.typing import NDArray
import torch

from src.ai.dqn_agent import DQNAgent, DQNConfig
from src.ai.rule_based_pilot import RuleBasedPilot
from src.ai.trainer import MILESTONE_SPECS, resolve_episode_outcome
from src.sim.arena_env import RaycastArenaEnv
from src.sim.entities import ArenaConfig


BENCHMARK_BASE_SEED: int = 70_000
CHUNK_SIZE: int = 25
BENCHMARK_FILENAME: str = "benchmark.json"
PILOT_LABELS: dict[str, str] = {
    "random": "Random actions",
    "stage1": "DQN stage 1 (untrained)",
    "stage2": "DQN stage 2 (novice)",
    "stage3": "DQN stage 3 (skilled)",
    "stage4": "DQN stage 4 (champion)",
    "rules": "Hand-written rules",
}

Policy = Callable[[NDArray[np.float32]], int]


@dataclass(frozen=True)
class Pilot:
    """A named policy plus the hook that resets it between episodes."""

    choose: Policy
    begin_episode: Callable[[], None] = lambda: None


@dataclass(frozen=True)
class EpisodeResult:
    """Score and ending of a single benchmark episode."""

    pilot: str
    reward: float
    cores: int
    outcome: str


def build_pilot(pilot: str, config: ArenaConfig, checkpoint_dir: Path, seed: int) -> Pilot:
    """Creates a named pilot.

    Args:
        pilot: Key from PILOT_LABELS.
        config: Arena configuration shared by all pilots.
        checkpoint_dir: Directory containing the milestone weights.
        seed: Seed for the random pilot.

    Returns:
        Pilot mapping observations to action indices.
    """
    if pilot == "random":
        rng = np.random.default_rng(seed)
        return Pilot(lambda _: int(rng.integers(0, config.action_dim)))
    if pilot == "rules":
        return Pilot(RuleBasedPilot(config).select_action)
    agent = DQNAgent(
        DQNConfig(obs_dim=config.observation_dim, action_dim=config.action_dim), device="cpu"
    )
    agent.load_checkpoint(checkpoint_dir / MILESTONE_SPECS[int(pilot[-1])][0])
    return Pilot(
        lambda observation: agent.select_action(observation, greedy=True)[0], agent.begin_episode
    )


def fly_episodes(pilot: str, first_seed: int, count: int, checkpoint_dir: str) -> list[EpisodeResult]:
    """Flies one pilot through consecutive seeded arenas.

    Args:
        pilot: Key from PILOT_LABELS.
        first_seed: Seed of the first arena.
        count: Number of consecutive seeds to fly.
        checkpoint_dir: Directory containing the milestone weights.

    Returns:
        One EpisodeResult per arena.
    """
    torch.set_num_threads(1)
    config = ArenaConfig()
    env = RaycastArenaEnv(config)
    flyer = build_pilot(pilot, config, Path(checkpoint_dir), first_seed)
    results: list[EpisodeResult] = []
    for seed in range(first_seed, first_seed + count):
        observation = env.reset(seed=seed)
        flyer.begin_episode()
        while True:
            step = env.step(flyer.choose(observation))
            observation = step.observation
            if step.terminated or step.truncated:
                break
        outcome = resolve_episode_outcome(env, step.terminated)
        results.append(EpisodeResult(pilot, env.episode_reward, env.episode_cores, outcome))
    return results


def summarize(pilot: str, results: list[EpisodeResult]) -> dict[str, float | int | str]:
    """Aggregates one pilot's episodes into means, standard errors, and outcome rates.

    Args:
        pilot: Key from PILOT_LABELS.
        results: Every episode flown by that pilot.

    Returns:
        JSON-serializable summary row.
    """
    count = len(results)
    cores = np.array([r.cores for r in results], dtype=np.float64)
    rewards = np.array([r.reward for r in results], dtype=np.float64)
    endings = [r.outcome for r in results]
    return {
        "pilot": PILOT_LABELS[pilot],
        "episodes": count,
        "mean_reward": round(float(rewards.mean()), 2),
        "mean_cores": round(float(cores.mean()), 2),
        "cores_standard_error": round(float(cores.std(ddof=1) / np.sqrt(count)), 2),
        "wall_crash_percent": round(100.0 * endings.count("wall") / count, 1),
        "mine_crash_percent": round(100.0 * endings.count("mine") / count, 1),
        "survived_percent": round(100.0 * endings.count("survived") / count, 1),
    }


def run_benchmark(episodes: int, checkpoint_dir: Path, workers: int) -> dict[str, object]:
    """Flies every pilot over the same seeds in parallel and collects the results.

    Args:
        episodes: Number of arenas flown by each pilot.
        checkpoint_dir: Directory containing the milestone weights.
        workers: Number of parallel worker processes.

    Returns:
        Dictionary holding the first seed and one summary row per pilot.
    """
    jobs = [
        (pilot, BENCHMARK_BASE_SEED + start, min(CHUNK_SIZE, episodes - start), str(checkpoint_dir))
        for pilot in PILOT_LABELS
        for start in range(0, episodes, CHUNK_SIZE)
    ]
    grouped: dict[str, list[EpisodeResult]] = {pilot: [] for pilot in PILOT_LABELS}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for chunk in pool.map(fly_episodes, *zip(*jobs)):
            grouped[chunk[0].pilot].extend(chunk)
    return {
        "first_seed": BENCHMARK_BASE_SEED,
        "summary": [summarize(pilot, results) for pilot, results in grouped.items()],
    }


def main() -> None:
    """Runs the benchmark from the command line, prints a table, and writes JSON."""
    parser = argparse.ArgumentParser(description="01 - Raycast Survival Arena benchmark")
    parser.add_argument("--episodes", type=int, default=500, help="Arenas flown by each pilot.")
    parser.add_argument("--checkpoints", type=Path, default=Path("checkpoints"))
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    report = run_benchmark(max(2, args.episodes), args.checkpoints, args.workers)
    target = args.checkpoints / BENCHMARK_FILENAME
    target.write_text(json.dumps(report, indent=1), encoding="utf-8")

    print(f"{'Pilot':<26}{'Reward':>9}{'Cores':>8}{'Wall':>8}{'Mine':>8}{'Survived':>10}")
    for row in report["summary"]:
        print(
            f"{row['pilot']:<26}{row['mean_reward']:>9.1f}{row['mean_cores']:>8.2f}"
            f"{row['wall_crash_percent']:>7.1f}%{row['mine_crash_percent']:>7.1f}%"
            f"{row['survived_percent']:>9.1f}%"
        )
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
