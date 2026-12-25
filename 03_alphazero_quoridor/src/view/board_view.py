"""Pygame-CE board renderer with a side panel showing what the AI is thinking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pygame

from src.sim.board import BoardSpec, QuoridorState
from src.view.layout import BoardLayout, action_name


Color = tuple[int, int, int]
BACKGROUND: Color = (12, 16, 24)
PANEL: Color = (17, 22, 33)
CELL: Color = (28, 36, 52)
TEXT: Color = (225, 235, 250)
MUTED: Color = (150, 168, 190)
AI_COLOR: Color = (244, 114, 48)
OTHER_COLOR: Color = (95, 185, 255)
WALL_COLOR: Color = (215, 200, 160)
THOUGHT: Color = (60, 235, 185)
PANEL_WIDTH: int = 330


@dataclass(frozen=True)
class ViewFrame:
    """Everything needed to draw one frame."""

    state: QuoridorState
    ai_seat: int
    stage_label: str
    opponent: str
    status: str
    points: tuple[float, float]
    win_chance: float
    shares: dict[int, float]
    targets: frozenset[int] = frozenset()
    hover: int | None = None
    last_action: int | None = None
    show_thoughts: bool = True


class BoardView:
    """Draws the board and the panel, either in a window or on a hidden surface."""

    def __init__(self, spec: BoardSpec, offscreen: bool = False) -> None:
        """Creates fonts and the drawing surface.

        Args:
            spec: Board tables.
            offscreen: Draws without opening a window, for tests and recordings.
        """
        self.spec = spec
        self.layout = BoardLayout(spec)
        self.offscreen = offscreen
        self.size = (self.layout.pixels + PANEL_WIDTH, self.layout.pixels)
        pygame.init()
        if offscreen:
            self.surface = pygame.Surface(self.size)
        else:
            pygame.display.set_caption("AI Game Studio | 03 - AlphaZero-Lite Quoridor")
            self.surface = pygame.display.set_mode(self.size)
        self.fonts = {
            size: pygame.font.SysFont("consolas", size, bold=size > 15) for size in (13, 15, 19)
        }

    def render(self, frame: ViewFrame) -> None:
        """Draws a complete frame.

        Args:
            frame: Position and AI telemetry to show.
        """
        self.surface.fill(BACKGROUND)
        self._draw_cells(frame)
        if frame.show_thoughts:
            self._draw_thoughts(frame)
        self._draw_walls(frame)
        self._draw_pawns(frame)
        self._draw_panel(frame)
        if not self.offscreen:
            pygame.display.flip()

    def save_screenshot(self, path: str | Path) -> None:
        """Writes the current frame to an image file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pygame.image.save(self.surface, str(path))

    def close(self) -> None:
        """Shuts Pygame down."""
        pygame.quit()

    def _colors(self, frame: ViewFrame) -> tuple[Color, Color]:
        """Returns the colors of player 0 and player 1."""
        return (AI_COLOR, OTHER_COLOR) if frame.ai_seat == 0 else (OTHER_COLOR, AI_COLOR)

    def _draw_cells(self, frame: ViewFrame) -> None:
        """Draws all cells, tinted goal rows and the cells a human may move to."""
        colors = self._colors(frame)
        for cell in range(self.spec.cells):
            rect = self.layout.cell_rect(cell)
            pygame.draw.rect(self.surface, CELL, rect, border_radius=8)
            for player in (0, 1):
                if (self.spec.goals[player] >> cell) & 1:
                    edge = pygame.Rect(rect.x + 10, 0, rect.width - 20, 4)
                    edge.y = rect.y - 10 if player == 0 else rect.bottom + 6
                    pygame.draw.rect(self.surface, colors[player], edge, border_radius=2)
            if cell in frame.targets:
                pygame.draw.rect(self.surface, OTHER_COLOR, rect, 2, border_radius=8)

    def _draw_thoughts(self, frame: ViewFrame) -> None:
        """Shades every considered action by its share of the search."""
        strongest = max(frame.shares.values(), default=1.0)
        for action, share in frame.shares.items():
            wall = self.spec.is_wall(action)
            rect = self.layout.wall_rect(action) if wall else self.layout.cell_rect(action)
            glow = pygame.Surface(rect.size, pygame.SRCALPHA)
            alpha = int(25 + 135 * share / strongest)
            pygame.draw.rect(glow, (*THOUGHT, alpha), glow.get_rect(), border_radius=6)
            self.surface.blit(glow, rect)

    def _draw_walls(self, frame: ViewFrame) -> None:
        """Draws placed walls, highlights the newest one and previews the hovered one."""
        placed = frame.state.horizontal | (frame.state.vertical << self.spec.slots)
        for index in range(2 * self.spec.slots):
            action = self.spec.cells + index
            if (placed >> index) & 1:
                color = (255, 245, 215) if action == frame.last_action else WALL_COLOR
                pygame.draw.rect(
                    self.surface, color, self.layout.wall_rect(action), border_radius=5
                )
        if frame.hover is not None and self.spec.is_wall(frame.hover):
            rect = self.layout.wall_rect(frame.hover)
            pygame.draw.rect(self.surface, OTHER_COLOR, rect, 2, border_radius=5)

    def _draw_pawns(self, frame: ViewFrame) -> None:
        """Draws both pawns and rings the one that moves next."""
        for player, color in enumerate(self._colors(frame)):
            cell = frame.state.pawns[player].bit_length() - 1
            center = self.layout.cell_rect(cell).center
            radius = self.layout.cell // 3
            pygame.draw.circle(self.surface, color, center, radius)
            if frame.state.to_move == player:
                pygame.draw.circle(self.surface, TEXT, center, radius + 5, 2)

    def _write(self, text: str, x: int, y: int, size: int = 15, color: Color = TEXT) -> None:
        """Writes one line of text."""
        self.surface.blit(self.fonts[size].render(text, True, color), (x, y))

    def _draw_panel(self, frame: ViewFrame) -> None:
        """Draws players, score, win chance, considered moves and key hints."""
        left = self.layout.pixels
        area = pygame.Rect(left, 0, PANEL_WIDTH, self.size[1])
        pygame.draw.rect(self.surface, PANEL, area)
        x = left + 20
        self._write("ALPHAZERO-LITE QUORIDOR", x, 20, 19)
        self._write(frame.status, x, 52, 19, THOUGHT)
        walls = frame.state.walls_left
        self._draw_player(x, 96, AI_COLOR, f"AI  {frame.stage_label}", walls[frame.ai_seat])
        self._draw_player(x, 146, OTHER_COLOR, frame.opponent, walls[1 - frame.ai_seat])
        self._write(f"Score  {frame.points[0]:g} : {frame.points[1]:g}", x, 200)
        self._write(f"AI's own win estimate  {frame.win_chance:.0%}", x, 238)
        self._draw_bar(x, 260, frame.win_chance, AI_COLOR)
        self._write("Moves the AI searched most", x, 300)
        ranked = sorted(frame.shares.items(), key=lambda item: -item[1])[:6]
        for row, (action, share) in enumerate(ranked):
            y = 326 + row * 34
            self._write(action_name(self.spec, action), x, y, 13, MUTED)
            self._write(f"{share:4.0%}", x + 254, y, 13, MUTED)
            self._draw_bar(x, y + 17, share, THOUGHT)
        self._write("1-4 AI stage    O opponent", x, 566, 13, MUTED)
        self._write("SPACE new game  S swap sides", x, 586, 13, MUTED)
        self._write("T thoughts      ESC quit", x, 606, 13, MUTED)

    def _draw_player(self, x: int, y: int, color: Color, name: str, walls: int) -> None:
        """Draws a player's color, name and remaining walls."""
        pygame.draw.circle(self.surface, color, (x + 8, y + 9), 8)
        self._write(name, x + 26, y)
        self._write("walls", x + 26, y + 20, 13, MUTED)
        for index in range(walls):
            bar = pygame.Rect(x + 74 + index * 12, y + 21, 6, 13)
            pygame.draw.rect(self.surface, WALL_COLOR, bar, border_radius=2)

    def _draw_bar(self, x: int, y: int, share: float, color: Color) -> None:
        """Draws a horizontal bar filled up to the given share."""
        track = pygame.Rect(x, y, PANEL_WIDTH - 40, 8)
        pygame.draw.rect(self.surface, CELL, track, border_radius=4)
        filled = track.copy()
        filled.width = int(track.width * min(1.0, max(0.0, share)))
        pygame.draw.rect(self.surface, color, filled, border_radius=4)
