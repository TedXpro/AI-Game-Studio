"""Entry point: train by self-play, or play against and watch the trained AI."""

from __future__ import annotations

import argparse
from pathlib import Path

import pygame
import torch

from src.ai.trainer import STAGES, SelfPlayTrainer, TrainConfig
from src.ai.workers import WorkerPool
from src.game_session import HUMAN, LOOKAHEAD, GameSession
from src.view.board_view import BoardView, ViewFrame


CHECKPOINT_DIR: Path = Path(__file__).resolve().parents[1] / "checkpoints"
MOVE_PAUSE_MS: int = 700
END_PAUSE_MS: int = 2500


def parse_args() -> argparse.Namespace:
    """Parses command line options."""
    parser = argparse.ArgumentParser(description="AlphaZero-Lite Quoridor")
    parser.add_argument("--watch", action="store_true", help="Watch the AI play a bot.")
    parser.add_argument("--stage", type=int, choices=tuple(STAGES), default=4, help="AI stage.")
    parser.add_argument("--simulations", type=int, default=200, help="Search effort per move.")
    parser.add_argument("--headless", action="store_true", help="Train from scratch.")
    parser.add_argument("--resume", action="store_true", help="Continue interrupted training.")
    parser.add_argument("--iterations", type=int, default=TrainConfig.iterations)
    parser.add_argument("--workers", type=int, default=6, help="Processes used for training.")
    parser.add_argument("--checkpoints", type=Path, default=CHECKPOINT_DIR)
    return parser.parse_args()


def build_frame(session: GameSession, hover: int | None, show_thoughts: bool) -> ViewFrame:
    """Collects what the renderer needs from the running game.

    Args:
        session: Running game.
        hover: Action under the mouse, if any.
        show_thoughts: Whether the search overlay is switched on.

    Returns:
        Frame description for the board view.
    """
    legal = session.legal() if session.human_to_move else set()
    return ViewFrame(
        state=session.state,
        ai_seat=session.ai_seat,
        stage_label=STAGES[session.stage][1].title(),
        opponent=session.opponent,
        status=session.status,
        points=(session.points["ai"], session.points["opponent"]),
        win_chance=session.win_chance,
        shares=session.shares,
        targets=frozenset(action for action in legal if not session.spec.is_wall(action)),
        hover=hover if hover in legal else None,
        last_action=session.last_action,
        show_thoughts=show_thoughts,
    )


def handle_key(session: GameSession, key: int) -> None:
    """Applies a keyboard command to the running game.

    Args:
        session: Running game.
        key: Pygame key code.
    """
    if pygame.K_1 <= key <= pygame.K_4:
        session.set_stage(key - pygame.K_0)
    elif key == pygame.K_o:
        session.next_opponent()
    elif key == pygame.K_s:
        session.swap_seats()
    elif key == pygame.K_SPACE:
        session.new_game()


def run_window(session: GameSession) -> None:
    """Runs the interactive window until it is closed.

    Args:
        session: Game to display and control.
    """
    view = BoardView(session.spec)
    clock = pygame.time.Clock()
    show_thoughts = True
    next_move_at = pygame.time.get_ticks() + MOVE_PAUSE_MS
    while True:
        hover = view.layout.action_at(pygame.mouse.get_pos())
        for event in pygame.event.get():
            escape = event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
            if event.type == pygame.QUIT or escape:
                view.close()
                return
            if event.type == pygame.KEYDOWN:
                show_thoughts ^= event.key == pygame.K_t
                handle_key(session, event.key)
                next_move_at = pygame.time.get_ticks() + MOVE_PAUSE_MS
            clicked = event.type == pygame.MOUSEBUTTONDOWN and event.button == 1
            if clicked and session.human_to_move:
                target = view.layout.action_at(event.pos)
                if target is not None and session.play(target):
                    next_move_at = pygame.time.get_ticks() + MOVE_PAUSE_MS
        view.render(build_frame(session, hover, show_thoughts))
        if pygame.time.get_ticks() >= next_move_at and not session.human_to_move:
            if not session.finished:
                session.advance()
                pause = END_PAUSE_MS if session.finished else MOVE_PAUSE_MS
                next_move_at = pygame.time.get_ticks() + pause
            elif session.opponent != HUMAN:
                session.new_game()
        clock.tick(60)


def main() -> None:
    """Starts training or the interactive window."""
    args = parse_args()
    if args.headless:
        schedule = TrainConfig(iterations=args.iterations)
        trainer = SelfPlayTrainer(args.checkpoints, schedule, resume=args.resume)
        with WorkerPool(args.workers) as pool:
            trainer.run(pool)
        return
    torch.set_num_threads(1)
    opponent = LOOKAHEAD if args.watch else HUMAN
    session = GameSession(args.checkpoints, args.simulations, opponent)
    if args.stage != session.stage:
        session.set_stage(args.stage)
    run_window(session)


if __name__ == "__main__":
    main()
