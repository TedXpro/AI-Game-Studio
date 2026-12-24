"""The four parts of the window: people, conversation, notebook and headline."""

from __future__ import annotations

import pygame

from src.ai.prompts import STAGES
from src.game_session import Investigation
from src.sim.case import HOURS, JOBS, PEOPLE
from src.view import theme


SIZE: tuple[int, int] = (1180, 760)
CHAT = pygame.Rect(300, 96, 856, 372)
INPUT = pygame.Rect(300, 480, 856, 44)
NOTES = pygame.Rect(300, 560, 856, 156)


def person_card(index: int) -> pygame.Rect:
    """Returns the area of a person's card."""
    return pygame.Rect(24, 96 + 157 * index, 252, 145)


def accuse_button(index: int) -> pygame.Rect:
    """Returns the area of a person's accuse button."""
    card = person_card(index)
    return pygame.Rect(card.x + 84, card.bottom - 46, 150, 34)


def note_cell(row: int, column: int) -> pygame.Rect:
    """Returns the area of one notebook cell."""
    return pygame.Rect(NOTES.x + 92 + 191 * column, NOTES.y + 28 + 32 * row, 183, 28)


def draw_headline(
    surface: pygame.Surface, fonts: theme.Fonts, game: Investigation, stage: int, status: str
) -> None:
    """Draws the task, the remaining questions and the selected stage."""
    case = game.case
    title = f"Who took the {case.treasure} from the {case.scene}?"
    theme.write(surface, fonts.title, title, theme.INK, (24, 18))
    line = f"{game.questions_left} questions left. Somebody lies about one hour."
    if game.accused:
        line = (
            f"{'Solved!' if game.solved else f'It was not {game.accused}.'} {case.thief} was in the "
            f"{case.scene} at {case.hour}, not in the {case.false_alibi}. Press F5 for a new case."
        )
    color = theme.QUIET if not game.accused else theme.GREEN if game.solved else theme.RED
    theme.write(surface, fonts.normal, line, color, (24, 58))
    theme.write(surface, fonts.small, f"Stage {stage}: {STAGES[stage]}", theme.AMBER, (880, 22))
    theme.write(surface, fonts.small, status, theme.QUIET, (880, 44))


def draw_people(
    surface: pygame.Surface, fonts: theme.Fonts, game: Investigation, selected: str
) -> None:
    """Draws a card with a portrait and an accuse button for everybody."""
    for index, name in enumerate(PEOPLE):
        card = person_card(index)
        color = theme.PERSON_COLORS[name]
        pygame.draw.rect(surface, theme.PANEL, card, border_radius=10)
        if name == selected:
            pygame.draw.rect(surface, color, card, 2, border_radius=10)
        _draw_portrait(surface, (card.x + 42, card.y + 60), color)
        theme.write(surface, fonts.bold, name, theme.INK, (card.x + 84, card.y + 10))
        for i, line in enumerate(theme.wrap(JOBS[name], fonts.small, 158)[:3]):
            theme.write(surface, fonts.small, line, theme.QUIET, (card.x + 84, card.y + 36 + 19 * i))
        if not game.accused:
            theme.button(surface, fonts.small, accuse_button(index), "Accuse", theme.RED)


def draw_conversation(
    surface: pygame.Surface, fonts: theme.Fonts, game: Investigation, selected: str,
    typed: str, waiting_for: str | None,
) -> None:
    """Draws the talk with the selected person and the text being typed."""
    pygame.draw.rect(surface, theme.PANEL, CHAT, border_radius=10)
    lines: list[tuple[str, tuple[int, int, int], bool]] = []
    for question, reply in game.talks[selected]:
        lines += [(line, theme.QUIET, False) for line in theme.wrap(question, fonts.normal, 800)]
        lines += [(line, theme.INK, True) for line in theme.wrap(reply.text, fonts.normal, 780)]
        if reply.attempts > 1:
            lines.append((f"(checked and rewritten, attempt {reply.attempts})", theme.AMBER, True))
    if waiting_for == selected:
        lines.append((f"{selected} is thinking...", theme.AMBER, True))
    if not lines:
        lines.append((f"Ask {selected} something, or click an hour in the notebook.", theme.QUIET, False))
    for i, (line, color, indented) in enumerate(lines[-13:]):
        x = CHAT.x + (38 if indented else 18)
        theme.write(surface, fonts.normal, line, color, (x, CHAT.y + 14 + 27 * i))
    pygame.draw.rect(surface, theme.PANEL, INPUT, border_radius=8)
    pygame.draw.rect(surface, theme.AMBER if game.can_ask else theme.LINE, INPUT, 1, border_radius=8)
    cursor = "|" if pygame.time.get_ticks() % 1000 < 500 else ""
    text, color = (typed + cursor, theme.INK) if typed else (f"Type a question for {selected}", theme.QUIET)
    theme.write(surface, fonts.normal, text, color, (INPUT.x + 16, INPUT.y + 9))


def draw_notebook(surface: pygame.Surface, fonts: theme.Fonts, game: Investigation) -> None:
    """Draws what everybody claimed; empty cells can be clicked to ask."""
    for column, hour in enumerate(HOURS):
        cell = note_cell(0, column)
        theme.write(surface, fonts.small, f"At {hour}", theme.QUIET, (cell.x + 4, NOTES.y))
    for row, person in enumerate(PEOPLE):
        y = note_cell(row, 0).y + 3
        theme.write(surface, fonts.small, person, theme.PERSON_COLORS[person], (NOTES.x + 4, y))
        for column, hour in enumerate(HOURS):
            cell = note_cell(row, column)
            note = game.notes.get((person, hour))
            if note is None:
                theme.button(surface, fonts.small, cell, "ask", enabled=game.can_ask)
                continue
            pygame.draw.rect(surface, theme.PANEL, cell, border_radius=8)
            company = "" if note.companions is None else ", ".join(sorted(note.companions)) or "alone"
            text = f"{note.place}: {company}" if company else note.place
            while fonts.small.size(text)[0] > cell.width - 12:
                text = f"{text[:-2]}…" if not text.endswith("…") else f"{text[:-2]}…"
            theme.write(surface, fonts.small, text, theme.INK, (cell.x + 7, cell.y + 3))
    hint = "Click a person or press Tab to switch. 1 to 4: stage. F5: new case."
    theme.write(surface, fonts.small, hint, theme.QUIET, (NOTES.x + 4, NOTES.bottom + 14))


def _draw_portrait(
    surface: pygame.Surface, center: tuple[int, int], color: tuple[int, int, int]
) -> None:
    """Draws a simple bust."""
    x, y = center
    pygame.draw.ellipse(surface, color, (x - 27, y + 12, 54, 44))
    pygame.draw.rect(surface, theme.PANEL, (x - 30, y + 38, 60, 22))
    pygame.draw.circle(surface, (236, 208, 180), (x, y - 6), 19)
    pygame.draw.circle(surface, color, (x, y - 10), 20, draw_top_left=True, draw_top_right=True)
    for side in (-7, 7):
        pygame.draw.circle(surface, theme.GROUND, (x + side, y - 4), 2)
