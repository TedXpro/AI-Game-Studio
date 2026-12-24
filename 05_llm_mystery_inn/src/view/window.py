"""Window in which the player questions people and accuses the thief."""

from __future__ import annotations

import random

import pygame

from src.ai.background import BackgroundSpeaker
from src.game_session import Investigation
from src.sim.case import HOURS, PEOPLE
from src.view import panels, theme


MAX_QUESTION_LENGTH: int = 90


class GameWindow:
    """Connects mouse and keyboard with an investigation."""

    def __init__(self, game: Investigation, speaker: BackgroundSpeaker, stage: int) -> None:
        """Opens the window.

        Args:
            game: Investigation to play.
            speaker: Source of answers.
            stage: First stage from 1 to 4.
        """
        pygame.init()
        pygame.display.set_caption("Mystery at the Grey Heron")
        self.surface = pygame.display.set_mode(panels.SIZE, pygame.SCALED | pygame.RESIZABLE)
        self.fonts = theme.Fonts()
        self.game = game
        self.speaker = speaker
        self.stage = stage
        self.selected = PEOPLE[0]
        self.typed = ""
        self.waiting_for: str | None = None

    def run(self) -> None:
        """Shows the game until the window is closed."""
        clock = pygame.time.Clock()
        while self.handle_events():
            self.receive_answer()
            self.draw()
            pygame.display.flip()
            clock.tick(30)
        pygame.quit()

    def handle_events(self) -> bool:
        """Processes input and returns False when the player quits."""
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                self.press_key(event)
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                self.click(event.pos)
        return True

    def press_key(self, event: pygame.event.Event) -> None:
        """Handles typing, stage keys, switching people and new cases."""
        if event.key == pygame.K_F5 and self.waiting_for is None:
            self.game.open_case(random.randrange(100_000))
        elif event.key == pygame.K_TAB:
            self.selected = PEOPLE[(PEOPLE.index(self.selected) + 1) % len(PEOPLE)]
        elif event.key == pygame.K_BACKSPACE:
            self.typed = self.typed[:-1]
        elif event.key in (pygame.K_RETURN, pygame.K_KP_ENTER):
            self.ask(self.selected, self.typed.strip())
        elif not self.typed and event.unicode in ("1", "2", "3", "4") and event.unicode:
            self.stage = int(event.unicode)
        elif event.unicode.isprintable() and len(self.typed) < MAX_QUESTION_LENGTH:
            self.typed += event.unicode

    def click(self, position: tuple[int, int]) -> None:
        """Handles clicks on people, accusations and notebook cells."""
        for row, person in enumerate(PEOPLE):
            if panels.accuse_button(row).collidepoint(position) and not self.game.accused:
                self.game.accuse(person)
            elif panels.person_card(row).collidepoint(position):
                self.selected = person
            for column, hour in enumerate(HOURS):
                if panels.note_cell(row, column).collidepoint(position):
                    self.selected = person
                    self.ask(person, f"Where were you at {hour}, and who was with you?", False)

    def ask(self, person: str, question: str, was_typed: bool = True) -> None:
        """Sends a question unless somebody is still answering."""
        if not question or self.waiting_for or not self.speaker.ready or not self.game.can_ask:
            return
        self.waiting_for = person
        self.speaker.submit(self.stage, self.game.ask(person, question))
        if was_typed:
            self.typed = ""

    def receive_answer(self) -> None:
        """Takes over a finished answer."""
        answer = self.speaker.poll()
        if answer is not None:
            self.game.record(*answer)
            self.waiting_for = None

    def draw(self) -> None:
        """Draws the whole window."""
        self.surface.fill(theme.GROUND)
        panels.draw_headline(self.surface, self.fonts, self.game, self.stage, self.speaker.status)
        panels.draw_people(self.surface, self.fonts, self.game, self.selected)
        panels.draw_conversation(
            self.surface, self.fonts, self.game, self.selected, self.typed, self.waiting_for
        )
        panels.draw_notebook(self.surface, self.fonts, self.game)
