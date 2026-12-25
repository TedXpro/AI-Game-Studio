"""Colors, fonts and text helpers of the game window."""

from __future__ import annotations

import pygame


INK = (236, 230, 218)
QUIET = (168, 158, 146)
GROUND = (28, 23, 28)
PANEL = (41, 34, 41)
LINE = (82, 70, 80)
AMBER = (236, 178, 86)
RED = (224, 98, 92)
GREEN = (120, 190, 140)
PERSON_COLORS: dict[str, tuple[int, int, int]] = {
    "Mira": (224, 142, 98), "Tomas": (128, 176, 132), "Edda": (170, 142, 214), "Ruben": (98, 168, 206),
}


class Fonts:
    """Fonts of the window, created once."""

    def __init__(self) -> None:
        """Loads the fonts after pygame has been started."""
        family = "segoeui,dejavusans,arial"
        self.title = pygame.font.SysFont("georgia,dejavuserif", 30, bold=True)
        self.normal = pygame.font.SysFont(family, 19)
        self.bold = pygame.font.SysFont(family, 19, bold=True)
        self.small = pygame.font.SysFont(family, 16)


def wrap(text: str, font: pygame.font.Font, width: int) -> list[str]:
    """Breaks a text into lines that fit a width.

    Args:
        text: Text to break at spaces.
        font: Font used to measure.
        width: Available pixels.

    Returns:
        Lines without trailing spaces.
    """
    lines: list[str] = [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if lines[-1] and font.size(longer)[0] > width:
            lines.append(word)
        else:
            lines[-1] = longer
    return lines


def write(
    surface: pygame.Surface, font: pygame.font.Font, text: str, color: tuple[int, int, int],
    position: tuple[int, int], centered: bool = False,
) -> None:
    """Draws one line of text at its top left corner or around its center."""
    image = font.render(text, True, color)
    surface.blit(image, image.get_rect(center=position) if centered else position)


def button(
    surface: pygame.Surface, font: pygame.font.Font, rect: pygame.Rect, text: str,
    color: tuple[int, int, int] = LINE, enabled: bool = True,
) -> None:
    """Draws a button that lights up under the mouse."""
    hovered = enabled and rect.collidepoint(pygame.mouse.get_pos())
    pygame.draw.rect(surface, color if hovered else PANEL, rect, border_radius=8)
    pygame.draw.rect(surface, color if enabled else LINE, rect, 1, border_radius=8)
    text_color = GROUND if hovered and color != LINE else INK if enabled else QUIET
    write(surface, font, text, text_color, rect.center, centered=True)
