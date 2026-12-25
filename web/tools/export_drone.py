"""Exports the drone networks and step-by-step reference flights for the browser version."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import torch

WEB = Path(__file__).resolve().parents[1]
PROJECT = WEB.parent / "01_rl_raycast_arena"
sys.path.insert(0, str(PROJECT))

from src.ai.dqn_agent import DQNAgent, DQNConfig
from src.ai.rule_based_pilot import RuleBasedPilot
from src.ai.trainer import MILESTONE_SPECS
from src.sim.arena_env import RaycastArenaEnv
from src.sim.entities import ArenaConfig


LAYERS: tuple[str, ...] = (
    "trunk.0.weight", "trunk.0.bias", "trunk.1.weight", "trunk.1.bias",
    "trunk.3.weight", "trunk.3.bias", "trunk.4.weight", "trunk.4.bias",
    "value_head.weight", "value_head.bias", "advantage_head.weight", "advantage_head.bias",
)


def load_agent(stage: int, config: ArenaConfig) -> DQNAgent:
    """Loads the drone of one training stage."""
    settings = DQNConfig(obs_dim=config.observation_dim, action_dim=config.action_dim)
    agent = DQNAgent(settings, device="cpu")
    agent.load_checkpoint(PROJECT / "checkpoints" / MILESTONE_SPECS[stage][0])
    return agent


def export_weights(agent: DQNAgent, stage: int) -> dict[str, int]:
    """Writes one network as raw little-endian floats and returns its description."""
    weights = agent.online_net.state_dict()
    flat = np.concatenate([weights[name].numpy().ravel() for name in LAYERS]).astype("<f4")
    (WEB / "models" / f"drone_stage{stage}.bin").write_bytes(flat.tobytes())
    return {"stage": stage, "floats": int(flat.size), "actionHold": agent.action_hold}


def describe_state(env: RaycastArenaEnv) -> dict[str, object]:
    """Copies everything that determines the next step."""
    return {
        "position": env.agent.position.tolist(),
        "velocity": env.agent.velocity.tolist(),
        "heading": env.agent.heading,
        "hazards": env.hazards.tolist(),
        "hazardVelocities": env.hazard_velocities.tolist(),
        "cores": env.cores.tolist(),
        "previousDanger": env._prev_danger.tolist(),
    }


def record_steps(agent: DQNAgent, config: ArenaConfig, count: int) -> list[dict[str, object]]:
    """Flies with random detours and records single steps with their exact outcome."""
    env = RaycastArenaEnv(config)
    rules = RuleBasedPilot(config)
    rng = np.random.default_rng(3)
    observation = env.reset(seed=1)
    rows: list[dict[str, object]] = []
    for tick in range(count * 7):
        q_values = agent.online_net.predict_single(observation, agent.device)
        action = int(rng.integers(6)) if rng.random() < 0.2 else int(np.argmax(q_values))
        before = describe_state(env)
        rule_action = rules.select_action(observation)
        result = env.step(action, endless=True)
        if tick % 7 == 0 or result.terminated or result.cores_collected:
            rows.append({
                "before": before, "action": action, "after": describe_state(env),
                "crashed": result.terminated, "collected": result.cores_collected,
                "observation": result.observation.tolist(),
                "qValues": agent.online_net.predict_single(
                    result.observation, agent.device
                ).tolist(),
                "ruleAction": rules.select_action(result.observation),
            })
        observation = result.observation
        if result.terminated:
            observation = env.reset(seed=100 + tick)
    return rows


def main() -> None:
    """Exports all four stages and the reference steps used by the parity test."""
    torch.set_num_threads(1)
    config = ArenaConfig()
    stages = [export_weights(load_agent(stage, config), stage) for stage in MILESTONE_SPECS]
    (WEB / "models" / "drone.json").write_text(json.dumps(stages), encoding="utf-8")
    rows = record_steps(load_agent(4, config), config, 120)
    target = WEB / "tests" / "drone_steps.json"
    target.write_text(json.dumps(rows, separators=(",", ":")), encoding="utf-8")
    print(f"{len(stages)} networks, {len(rows)} reference steps, "
          f"{sum(row['crashed'] for row in rows)} crashes, "
          f"{sum(row['collected'] for row in rows)} cores")


if __name__ == "__main__":
    main()
