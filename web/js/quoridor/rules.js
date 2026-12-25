/**
 * @file Quoridor rules on a 5x5 board. Mirrors src/sim/board.py, rules.py and graph_path.py.
 *
 * Sets of cells are integers with one bit per cell. `openSouth` and `openEast` hold the cells
 * whose southern or eastern side is open.
 */

export const SIZE = 5;
export const SIDE = SIZE - 1;
export const CELLS = SIZE * SIZE;
export const SLOTS = SIDE * SIDE;
export const ACTIONS = CELLS + 2 * SLOTS;
export const WALLS = 3;
export const MAX_PLIES = 60;
export const NO_WINNER = -1;
export const DRAW = 2;

const FULL_SOUTH = (1 << (SIZE * SIDE)) - 1;
const FULL_EAST = Array.from({ length: SIZE }, (_, r) => ((1 << SIDE) - 1) << (SIZE * r))
  .reduce((a, b) => a | b);
const GOALS = [(1 << SIZE) - 1, ((1 << SIZE) - 1) << (SIZE * SIDE)];

/** Returns the starting position; player 0 travels up and player 1 travels down. */
export function initialState() {
  const middle = SIZE >> 1;
  return {
    pawns: [SIZE * SIDE + middle, middle], wallsLeft: [WALLS, WALLS], horizontal: 0, vertical: 0,
    openSouth: FULL_SOUTH, openEast: FULL_EAST, toMove: 0, ply: 0, winner: NO_WINNER,
  };
}

/** Tells whether an action places a wall instead of moving the pawn. */
export const isWall = (action) => action >= CELLS;

/** Splits a wall action into slot row, slot column and orientation. */
export function describeWall(action) {
  const index = action - CELLS;
  const slot = index % SLOTS;
  return { row: Math.floor(slot / SIDE), col: slot % SIDE, horizontal: index < SLOTS };
}

/** Returns the action that places a given wall. */
export function wallAction(row, col, horizontal) {
  return CELLS + (horizontal ? 0 : SLOTS) + row * SIDE + col;
}

/** The four single steps north, south, east and west; blocked steps give 0. */
const STEPS = [
  (cells, south) => (cells >> SIZE) & south,
  (cells, south) => (cells & south) << SIZE,
  (cells, south, east) => (cells & east) << 1,
  (cells, south, east) => (cells >> 1) & east,
];

/** Returns every cell one step away from a set of cells. */
function neighbours(cells, south, east) {
  return STEPS.reduce((reached, step) => reached | step(cells, south, east), 0);
}

/** Counts the steps from a cell to a goal row, or returns -1 when there is no way. */
export function distance(start, goal, south, east) {
  let seen = 1 << start;
  let frontier = seen;
  for (let steps = 0; ; steps += 1) {
    if (frontier & goal) return steps;
    frontier = neighbours(frontier, south, east) & ~seen;
    if (!frontier) return -1;
    seen |= frontier;
  }
}

/** Shortest distances of both players to their goals. */
export function distancesToGoal(state) {
  return state.pawns.map((cell, i) => distance(cell, GOALS[i], state.openSouth, state.openEast));
}

/** Finds all cells the pawn may move to, including jumps over the other pawn. */
function pawnTargets({ pawns, toMove, openSouth, openEast }) {
  const own = 1 << pawns[toMove];
  const other = 1 << pawns[1 - toMove];
  const targets = neighbours(own, openSouth, openEast);
  if (!(targets & other)) return targets;
  const direction = STEPS.findIndex((step) => step(own, openSouth, openEast) === other);
  const straight = STEPS[direction](other, openSouth, openEast);
  if (straight) return (targets & ~other) | straight;
  const sideways = direction < 2 ? [2, 3] : [0, 1];
  return sideways.reduce(
    (cells, d) => cells | STEPS[d](other, openSouth, openEast), targets & ~other,
  );
}

/** Returns the open sides that remain after placing a wall. */
function closeSides(state, { row, col, horizontal }) {
  const cell = 1 << (row * SIZE + col);
  return horizontal
    ? [state.openSouth & ~(cell | (cell << 1)), state.openEast]
    : [state.openSouth, state.openEast & ~(cell | (cell << SIZE))];
}

/** Checks that a wall neither crosses nor overlaps another one. */
function fits(state, { row, col, horizontal }) {
  const slot = row * SIDE + col;
  const lane = horizontal ? state.horizontal : state.vertical;
  if (((state.horizontal | state.vertical) >> slot) & 1) return false;
  const [index, offset] = horizontal ? [col, 1] : [row, SIDE];
  const before = index > 0 && (lane >> (slot - offset)) & 1;
  const after = index < SIDE - 1 && (lane >> (slot + offset)) & 1;
  return !before && !after;
}

/** Lists all walls that fit and leave both players a way to their goal. */
function legalWalls(state) {
  if (state.wallsLeft[state.toMove] === 0) return [];
  const walls = [];
  for (let action = CELLS; action < ACTIONS; action += 1) {
    const wall = describeWall(action);
    if (!fits(state, wall)) continue;
    const [south, east] = closeSides(state, wall);
    if (state.pawns.every((cell, i) => distance(cell, GOALS[i], south, east) >= 0)) {
      walls.push(action);
    }
  }
  return walls;
}

/**
 * Lists every legal action, pawn moves first. A boxed-in pawn without walls passes.
 * @param {object} state Unfinished position.
 * @returns {number[]} Action numbers in increasing order.
 */
export function legalActions(state) {
  const targets = pawnTargets(state);
  const actions = [];
  for (let cell = 0; cell < CELLS; cell += 1) if ((targets >> cell) & 1) actions.push(cell);
  actions.push(...legalWalls(state));
  return actions.length ? actions : [state.pawns[state.toMove]];
}

/**
 * Plays a legal action.
 * @param {object} state Position before the action.
 * @param {number} action Legal action number.
 * @returns {object} New position; the old one is not changed.
 */
export function applyAction(state, action) {
  const mover = state.toMove;
  const ply = state.ply + 1;
  const next = { ...state, toMove: 1 - mover, ply, winner: ply >= MAX_PLIES ? DRAW : NO_WINNER };
  if (!isWall(action)) {
    next.pawns = state.pawns.map((cell, i) => (i === mover ? action : cell));
    if ((1 << action) & GOALS[mover]) next.winner = mover;
    return next;
  }
  const wall = describeWall(action);
  const slot = 1 << (wall.row * SIDE + wall.col);
  next.wallsLeft = state.wallsLeft.map((left, i) => (i === mover ? left - 1 : left));
  if (wall.horizontal) next.horizontal |= slot;
  else next.vertical |= slot;
  [next.openSouth, next.openEast] = closeSides(state, wall);
  return next;
}

export const EDGES = Object.freeze({ south: FULL_SOUTH, east: FULL_EAST });
