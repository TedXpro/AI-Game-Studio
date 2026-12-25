/**
 * @file The clickable board. Every cell and wall slot is a real button, so the game also
 * works with a keyboard and a screen reader.
 */

import { CELLS, describeWall, SIDE, SIZE, SLOTS, wallAction } from "./rules.js";

const CELL = 72;
const GAP = 18;
const TOTAL = SIZE * CELL + SIDE * GAP;
const PITCH = CELL + GAP;
const COLUMNS = "abcde";

/** Places an element using board units, so the board can have any size on screen. */
function place(element, x, y, width, height) {
  const percent = (units) => `${(100 * units) / TOTAL}%`;
  Object.assign(element.style, {
    left: percent(x), top: percent(y), width: percent(width), height: percent(height),
  });
}

/** Position and size of a wall in board units. */
function wallBox({ row, col, horizontal }) {
  const long = 2 * CELL + GAP;
  return horizontal
    ? [col * PITCH, row * PITCH + CELL + 4, long, GAP - 8]
    : [col * PITCH + CELL + 4, row * PITCH, GAP - 8, long];
}

/** Clickable area of a wall slot: the part of the gap nearest to the wall's middle. */
function slotBox({ row, col, horizontal }) {
  const along = horizontal ? col : row;
  const start = along === 0 ? 0 : along * PITCH + CELL / 2;
  const end = along === SIDE - 1 ? TOTAL : (along + 1) * PITCH + CELL / 2;
  return horizontal
    ? [start, row * PITCH + CELL, end - start, GAP]
    : [col * PITCH + CELL, start, GAP, end - start];
}

/** Names a cell or wall for screen readers, for example "c3". */
export function describeAction(action) {
  if (action < CELLS) return `${COLUMNS[action % SIZE]}${SIZE - Math.floor(action / SIZE)}`;
  const { row, col, horizontal } = describeWall(action);
  const kind = horizontal ? "horizontal wall below" : "vertical wall right of";
  return `${kind} ${COLUMNS[col]}${SIZE - row}`;
}

/** Draws positions and reports which action the player picked. */
export class Board {
  /**
   * @param {HTMLElement} root Empty element that becomes the board.
   * @param {(action: number) => void} onPick Called with a legal action.
   */
  constructor(root, onPick) {
    this.root = root;
    this.onPick = onPick;
    this.touched = -1;
    this.buttons = [];
    this.temporary = [];
    for (let cell = 0; cell < CELLS; cell += 1) this.addCell(cell);
    for (let slot = 0; slot < SLOTS; slot += 1) {
      for (const horizontal of [true, false]) {
        this.addSlot(wallAction(Math.floor(slot / SIDE), slot % SIDE, horizontal));
      }
    }
    this.pawns = [0, 1].map(() => root.appendChild(document.createElement("i")));
    this.preview = root.appendChild(document.createElement("i"));
    this.preview.className = "wall preview you";
    this.preview.hidden = true;
  }

  /** Adds the button of one cell. */
  addCell(cell) {
    const button = this.addButton(cell, "cell");
    place(button, (cell % SIZE) * PITCH, Math.floor(cell / SIZE) * PITCH, CELL, CELL);
    button.addEventListener("click", () => this.onPick(cell));
  }

  /** Adds the button of one wall slot; on touch screens the first tap only shows the wall. */
  addSlot(action) {
    const wall = describeWall(action);
    const button = this.addButton(action, "slot");
    place(button, ...slotBox(wall));
    const show = () => {
      place(this.preview, ...wallBox(wall));
      this.preview.hidden = false;
    };
    button.addEventListener("pointerenter", show);
    button.addEventListener("focus", show);
    for (const type of ["pointerleave", "blur"]) {
      button.addEventListener(type, () => { this.preview.hidden = true; });
    }
    button.addEventListener("click", (event) => {
      if (event.pointerType === "touch" && this.touched !== action) {
        this.touched = action;
        show();
        return;
      }
      this.onPick(action);
    });
  }

  /** Creates a button and remembers it under its action number. */
  addButton(action, className) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = className;
    this.buttons[action] = button;
    return this.root.appendChild(button);
  }

  /** Adds a wall that is removed at the next drawing. */
  addWall(action, className, opacity = 1) {
    const wall = document.createElement("i");
    wall.className = `wall ${className}`;
    wall.style.opacity = opacity;
    place(wall, ...wallBox(describeWall(action)));
    this.temporary.push(this.root.appendChild(wall));
  }

  /**
   * Shows a position.
   * @param {object} state Position to draw.
   * @param {{legal: number[], seat: number, owners: Map<number, string>, thoughts: Map}} view
   * Actions the player may pick, the player's side, who placed each wall and how much the AI
   * looked at each action.
   */
  draw(state, { legal, seat, owners, thoughts }) {
    this.touched = -1;
    this.preview.hidden = true;
    this.temporary.splice(0).forEach((element) => element.remove());
    const allowed = new Set(legal);
    this.buttons.forEach((button, action) => {
      button.disabled = !allowed.has(action);
      button.setAttribute("aria-label", this.label(state, seat, action));
      if (action < CELLS) this.paintCell(button, action, seat, allowed, thoughts);
    });
    owners.forEach((owner, action) => this.addWall(action, owner));
    for (const [action, share] of thoughts) {
      if (action >= CELLS && share >= 0.03) {
        this.addWall(action, "thought", Math.min(0.75, 0.15 + share));
      }
    }
    state.pawns.forEach((cell, player) => {
      this.pawns[player].className = `pawn ${player === seat ? "you" : "ai"}`;
      const inset = 14;
      place(this.pawns[player], (cell % SIZE) * PITCH + inset,
        Math.floor(cell / SIZE) * PITCH + inset, CELL - 2 * inset, CELL - 2 * inset);
    });
  }

  /** Colors a cell by goal, legal moves and the AI's attention. */
  paintCell(button, cell, seat, allowed, thoughts) {
    const goalRow = seat === 0 ? 0 : SIZE - 1;
    const row = Math.floor(cell / SIZE);
    button.className = "cell";
    button.classList.toggle("move", allowed.has(cell));
    button.classList.toggle(seat === 0 ? "goal-you" : "goal-ai", row === 0);
    button.classList.toggle(seat === 0 ? "goal-ai" : "goal-you", row === SIZE - 1);
    button.dataset.goal = String(row === goalRow);
    const share = thoughts.get(cell) ?? 0;
    button.textContent = share >= 0.03 ? `${Math.round(100 * share)}%` : "";
    const tint = Math.round(Math.min(70, 100 * share));
    button.style.background = share >= 0.03 ? `color-mix(in srgb, var(--ai) ${tint}%, var(--cell))` : "";
  }

  /** Describes a button, including who stands on a cell. */
  label(state, seat, action) {
    const owner = state.pawns.indexOf(action);
    if (owner < 0) return describeAction(action);
    return `${describeAction(action)}, ${owner === seat ? "your pawn" : "opponent's pawn"}`;
  }
}
