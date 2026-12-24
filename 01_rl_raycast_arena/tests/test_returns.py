"""Unit tests for held actions and multi-step returns."""

from __future__ import annotations

import numpy as np
import pytest

from src.ai.dqn_agent import DQNAgent, DQNConfig
from src.ai.returns import MultiStepWindow


STATE = np.zeros(4, dtype=np.float32)


def test_window_discounts_rewards_and_emits_one_transition_per_decision() -> None:
    """Checks return values and timing for two-tick holds spanning two decisions."""
    window = MultiStepWindow(action_hold=2, decisions=2, gamma=0.5)
    emitted = [window.add_tick(STATE, tick, 1.0, False) for tick in range(8)]
    assert [len(batch) for batch in emitted] == [0, 0, 0, 1, 0, 1, 0, 1]
    first = emitted[3][0]
    assert first.action == 0
    assert first.discounted_return == pytest.approx(1.0 + 0.5 + 0.25 + 0.125)


def test_crash_reaches_every_pending_decision() -> None:
    """Checks that a crash completes all open windows with the penalty discounted by delay."""
    window = MultiStepWindow(action_hold=1, decisions=3, gamma=0.5)
    window.add_tick(STATE, 0, 0.0, False)
    window.add_tick(STATE, 1, 0.0, False)
    completed = window.add_tick(STATE, 2, -8.0, True)
    assert [d.action for d in completed] == [0, 1, 2]
    assert [d.discounted_return for d in completed] == pytest.approx([-2.0, -4.0, -8.0])
    assert window.add_tick(STATE, 3, 0.0, False) == []


def test_agent_holds_actions_and_restarts_the_hold_each_episode() -> None:
    """Checks that a new decision happens only after the hold or an episode reset."""
    agent = DQNAgent(DQNConfig(obs_dim=4, action_hold=3), seed=1, device="cpu")
    states = [np.full(4, value, dtype=np.float32) for value in (0.1, 5.0, -5.0, 9.0)]
    q_values = [agent.select_action(state, greedy=True)[1] for state in states]
    np.testing.assert_array_equal(q_values[0], q_values[2])
    assert not np.array_equal(q_values[0], q_values[3])
    agent.begin_episode()
    np.testing.assert_array_equal(agent.select_action(states[1], greedy=True)[1],
                                  agent.online_net.predict_single(states[1], agent.device))
