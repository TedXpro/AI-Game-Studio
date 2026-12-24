"""Unit tests for the rule-based baseline pilot and the parallel benchmark."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from src.ai.rule_based_pilot import RuleBasedPilot
from src.benchmark import PILOT_LABELS, fly_episodes, summarize
from src.sim.arena_env import RaycastArenaEnv
from src.sim.entities import Action, ArenaConfig


CHECKPOINT_DIR = str(Path(__file__).resolve().parents[1] / "checkpoints")


def observe_scene(core: tuple[float, float], mine: tuple[float, float]) -> np.ndarray:
    """Places the drone at the arena centre facing right with one core and one mine."""
    env = RaycastArenaEnv(ArenaConfig(num_hazards=1, num_cores=1, hazard_speed=0.0), seed=1)
    env.reset(seed=1)
    env.agent.heading = 0.0
    env.cores[0] = np.array(core, dtype=np.float32)
    env.hazards[0] = np.array(mine, dtype=np.float32)
    return env.step(int(Action.COAST)).observation


def test_rule_based_pilot_chases_cores_and_avoids_mines() -> None:
    """Checks that the pilot flies at an open core and turns away from a blocking mine."""
    pilot = RuleBasedPilot(ArenaConfig(num_hazards=1, num_cores=1))
    far_corner = (60.0, 60.0)
    assert pilot.select_action(observe_scene((600.0, 300.0), far_corner)) == int(Action.THRUST)
    assert pilot.select_action(observe_scene((500.0, 400.0), far_corner)) == int(Action.THRUST_RIGHT)
    blocked = pilot.select_action(observe_scene((600.0, 300.0), (480.0, 300.0)))
    assert blocked in (int(Action.TURN_LEFT), int(Action.TURN_RIGHT))


def test_benchmark_is_reproducible_and_covers_every_pilot() -> None:
    """Checks that the same seeds give the same results and that summaries are consistent."""
    for pilot in ("random", "rules", "stage4"):
        first = fly_episodes(pilot, 70_000, 2, CHECKPOINT_DIR)
        assert first == fly_episodes(pilot, 70_000, 2, CHECKPOINT_DIR)
        row = summarize(pilot, first)
        assert row["pilot"] == PILOT_LABELS[pilot]
        endings = ("wall_crash_percent", "mine_crash_percent", "survived_percent")
        assert abs(sum(float(row[key]) for key in endings) - 100.0) < 0.2
