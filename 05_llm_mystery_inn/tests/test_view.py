"""Tests of the window without a visible screen and without a language model."""

from __future__ import annotations

import os
import time

import pygame
import pytest

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

from src.ai.background import BackgroundSpeaker
from src.game_session import QUESTIONS_PER_CASE, Investigation
from src.sim.case import HOURS, PEOPLE
from src.view import panels, theme
from src.view.window import GameWindow


@pytest.fixture(name="window")
def open_window() -> GameWindow:
    """Opens a window whose characters answer with plain sentences."""
    speaker = BackgroundSpeaker(lambda: None)
    window = GameWindow(Investigation(3), speaker, 4)
    wait_until(lambda: speaker.ready)
    return window


def wait_until(condition) -> None:
    """Waits up to five seconds."""
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline
        time.sleep(0.005)


def finish_answer(window: GameWindow) -> None:
    """Waits for the current answer."""

    def received() -> bool:
        """Takes over an answer and tells whether nobody is thinking any more."""
        window.receive_answer()
        return window.waiting_for is None

    wait_until(received)


def test_clicking_the_notebook_fills_it(window: GameWindow) -> None:
    """Asks everybody about one hour and accuses the thief with the mouse."""
    for row in range(len(PEOPLE)):
        window.click(panels.note_cell(row, 1).center)
        window.draw()
        finish_answer(window)
    assert {(person, HOURS[1]) for person in PEOPLE} == set(window.game.notes)
    assert window.game.questions_left == QUESTIONS_PER_CASE - len(PEOPLE)
    window.click(panels.accuse_button(PEOPLE.index(window.game.case.thief)).center)
    window.draw()
    assert window.game.solved


def test_the_ending_explains_the_clue(window: GameWindow) -> None:
    """Accuses the wrong person in a case where innocent people visited the scene."""
    window.game.open_case(23576)
    window.game.accuse("Tomas")
    assert window.game.verdict() == (
        "It was Edda, not Tomas. Edda claimed to be alone in the stable at ten, "
        "but Tomas and Ruben were there and did not see Edda."
    )
    window.draw()
    cells = {name: panels.note_cell(PEOPLE.index(name), 2) for name in PEOPLE}
    frames = {name: window.surface.get_at((cell.centerx, cell.y))[:3] for name, cell in cells.items()}
    assert frames["Edda"] == theme.RED
    assert frames["Tomas"] == frames["Ruben"] == theme.GREEN
    assert frames["Mira"] not in (theme.RED, theme.GREEN)


def test_every_ending_fits_into_the_window(window: GameWindow) -> None:
    """Measures the explanation of many cases, including one without witnesses."""
    kinds = set()
    for seed in (*range(1000), 1598):
        window.game.open_case(seed)
        window.game.accuse(next(name for name in PEOPLE if name != window.game.case.thief))
        assert window.fonts.normal.size(window.game.verdict())[0] <= panels.SIZE[0] - 48
        kinds.add(len(window.game.case.witnesses))
    assert kinds == {0, 2, 3}


def test_typing_asks_and_digits_choose_the_stage(window: GameWindow) -> None:
    """Types a question that contains a digit after choosing a stage."""

    def press(key: int, text: str = "") -> None:
        """Presses one key."""
        window.press_key(pygame.event.Event(pygame.KEYDOWN, key=key, unicode=text))

    press(pygame.K_2, "2")
    assert window.stage == 2 and window.typed == ""
    for letter in "Where were you at 9?":
        press(pygame.key.key_code(letter) if letter.isalnum() else 0, letter)
    press(pygame.K_RETURN)
    finish_answer(window)
    window.draw()
    assert ("Mira", "nine") in window.game.notes and window.stage == 2
    press(pygame.K_TAB)
    assert window.selected == "Tomas"
