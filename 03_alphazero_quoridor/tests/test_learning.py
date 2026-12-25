"""Tests for the network, self-play data, the training loop and the game window."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from src.ai.learner import Learner
from src.ai.policy_value_net import NetConfig, PolicyValueNet
from src.ai.self_play import SelfPlayConfig, SelfPlayer
from src.ai.trainer import HISTORY_FILENAME, STAGES, SelfPlayTrainer, TrainConfig, TrainingHistory
from src.ai.workers import WorkerPool
from src.game_session import CHAMPION, HUMAN, LOOKAHEAD, GameSession
from src.main import build_frame
from src.view.board_view import BoardView


SMALL_NET = NetConfig(channels=8, blocks=1, max_plies=24)
FAST_PLAY = SelfPlayConfig(simulations=8, parallel_games=4)


@pytest.fixture(scope="module")
def trained_folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Runs a miniature training once and shares its output folder."""
    folder = tmp_path_factory.mktemp("training")
    schedule = TrainConfig(
        iterations=2, games_per_iteration=4, steps_per_iteration=4, batch_size=16,
        match_openings=1, reference="lookahead1", novice_iteration=1, skilled_iteration=2,
        train_threads=1,
    )
    with WorkerPool(1) as pool:
        SelfPlayTrainer(folder, schedule, SMALL_NET, FAST_PLAY).run(pool)
    return folder


def test_checkpoint_roundtrip_keeps_predictions(tmp_path: Path) -> None:
    """Checks that a saved network gives identical answers after loading."""
    net = PolicyValueNet(SMALL_NET)
    planes = np.random.default_rng(0).random((3, 7, 5, 5), dtype=np.float32)
    net.save(tmp_path / "net.pt", generation=7)
    restored, generation = PolicyValueNet.load(tmp_path / "net.pt")
    assert generation == 7 and restored.config == SMALL_NET
    for before, after in zip(net.evaluate(planes), restored.evaluate(planes)):
        np.testing.assert_array_equal(before, after)


def test_self_play_examples_are_valid_and_repeatable() -> None:
    """Checks policies, result labels and determinism of self-play."""
    net = PolicyValueNet(SMALL_NET)
    first = SelfPlayer(net, FAST_PLAY, seed=5).play(6)
    second = SelfPlayer(net, FAST_PLAY, seed=5).play(6)
    np.testing.assert_array_equal(first.policies, second.policies)
    assert len(first.values) == sum(first.lengths) and len(first.winners) == 6
    np.testing.assert_allclose(first.policies.sum(axis=1), 1.0, atol=2e-3)
    start = 0
    for length, winner in zip(first.lengths, first.winners):
        labels = first.values[start : start + length]
        if winner in (0, 1):
            assert labels[-1] == 1.0 and np.all(labels[1:] == -labels[:-1])
        else:
            assert not labels.any()
        start += length


def test_learner_fits_a_small_set_of_examples() -> None:
    """Checks that both losses fall clearly when training on a few games."""
    net = PolicyValueNet(SMALL_NET)
    records = SelfPlayer(net, FAST_PLAY, seed=1).play(4)
    learner = Learner(net, learning_rate=5e-3, weight_decay=0.0, seed=0)
    before = learner.train(records, steps=5, batch_size=32)
    learner.train(records, steps=150, batch_size=32)
    after = learner.train(records, steps=5, batch_size=32)
    assert after[0] < 0.8 * before[0]
    assert after[1] < before[1]


def test_training_writes_all_stages_and_history(trained_folder: Path) -> None:
    """Checks the files a training run must leave behind."""
    for filename, _ in STAGES.values():
        PolicyValueNet.load(trained_folder / filename)
    history = TrainingHistory.load_json(trained_folder / HISTORY_FILENAME)
    assert history.games == [4, 8]
    assert len(history.reference_score) == len(history.promoted) == 2
    assert not (trained_folder / "candidate.pt").exists()


def test_interrupted_training_continues_exactly(tmp_path: Path) -> None:
    """Stops a run after two of three iterations and expects the same final network."""
    schedule = TrainConfig(
        iterations=3, games_per_iteration=3, steps_per_iteration=3, batch_size=16,
        match_openings=1, reference="random", gate_score=0.0, train_threads=1,
    )

    class StoppedTrainer(SelfPlayTrainer):
        """Trainer that fails at the start of the third iteration, like a restart."""

        def _iterate(self, pool: WorkerPool, iteration: int) -> None:
            """Raises an error in place of the third iteration."""
            if iteration == 3:
                raise KeyboardInterrupt
            super()._iterate(pool, iteration)

    with WorkerPool(1) as pool:
        whole = SelfPlayTrainer(tmp_path / "whole", schedule, SMALL_NET, FAST_PLAY)
        whole.run(pool)
        with pytest.raises(KeyboardInterrupt):
            StoppedTrainer(tmp_path / "split", schedule, SMALL_NET, FAST_PLAY).run(pool)
        rest = SelfPlayTrainer(tmp_path / "split", schedule, SMALL_NET, FAST_PLAY, resume=True)
        rest.run(pool)
    assert rest.history.policy_loss == whole.history.policy_loss
    for name, tensor in whole.net.state_dict().items():
        assert torch.equal(tensor, rest.net.state_dict()[name]), name


def test_session_runs_every_stage_and_opponent(trained_folder: Path) -> None:
    """Plays with all four stages, and checks turns, illegal clicks and scoring."""
    session = GameSession(trained_folder, simulations=6, seed=0)
    assert session.opponent == HUMAN and session.human_to_move
    assert not session.play(0)
    assert session.play(17) and not session.human_to_move
    session.advance()
    assert session.human_to_move and session.shares
    for stage, opponent in zip(STAGES, (LOOKAHEAD, CHAMPION, HUMAN, LOOKAHEAD)):
        session.next_opponent()
        session.set_stage(stage)
        assert session.opponent == opponent and session.stage == stage
    while not session.finished:
        session.advance()
    assert sum(session.points.values()) == 1.0


def test_window_draws_and_maps_clicks_to_actions(trained_folder: Path, tmp_path: Path) -> None:
    """Renders a frame without a window and clicks on every cell and wall."""
    session = GameSession(trained_folder, simulations=6, seed=0)
    session.play(17)
    session.advance()
    view = BoardView(session.spec, offscreen=True)
    view.render(build_frame(session, session.spec.wall_action(1, 1, True), True))
    view.save_screenshot(tmp_path / "board.png")
    assert (tmp_path / "board.png").stat().st_size > 1000
    layout, spec = view.layout, session.spec
    for action in range(spec.action_dim):
        if not spec.is_wall(action):
            assert layout.action_at(layout.cell_rect(action).center) == action
            continue
        rect = layout.wall_rect(action)
        near = layout.cell - 3
        point = (rect.x + near, rect.centery) if rect.width > rect.height else (rect.centerx, rect.y + near)
        assert layout.action_at(point) == action
    view.close()
