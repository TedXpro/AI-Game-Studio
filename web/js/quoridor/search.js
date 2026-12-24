/**
 * @file Tree search guided by the network, and the look-ahead bot. Mirrors src/ai/mcts.py
 * and src/ai/players.py.
 */

import { encode, viewedAction } from "./network.js";
import { applyAction, distancesToGoal, DRAW, isWall, legalActions, NO_WINNER } from "./rules.js";

const EXPLORATION = 1.6;
const UNVISITED_PENALTY = 0.2;

/** A position in the tree with statistics for each legal action. */
class Node {
  constructor(state, actions, priors, value) {
    Object.assign(this, { state, actions, priors, value });
    this.visits = new Float64Array(actions.length);
    this.totals = new Float64Array(actions.length);
    this.children = new Array(actions.length).fill(null);
    this.count = 0;
    this.sum = 0;
  }

  /** Average result for the player to move, from -1 to 1. */
  get mean() {
    return (this.value + this.sum) / (1 + this.count);
  }

  /** Picks the action with the best balance of result, prior and curiosity. */
  bestIndex() {
    const baseline = this.mean - UNVISITED_PENALTY;
    const scale = EXPLORATION * Math.sqrt(this.count + 1);
    let best = 0;
    let bestScore = -Infinity;
    for (let i = 0; i < this.actions.length; i += 1) {
      const quality = this.visits[i] > 0 ? this.totals[i] / this.visits[i] : baseline;
      const score = quality + (scale * this.priors[i]) / (1 + this.visits[i]);
      if (score > bestScore) [best, bestScore] = [i, score];
    }
    return best;
  }
}

/** Creates a node by asking the network about a position. */
function expand(network, state) {
  if (state.winner !== NO_WINNER) return new Node(state, [], [], state.winner === DRAW ? 0 : -1);
  const { logits, value } = network.evaluate(encode(state));
  const actions = legalActions(state);
  const scores = actions.map((action) => logits[viewedAction(action, state.toMove === 1)]);
  const top = Math.max(...scores);
  const weights = scores.map((score) => Math.exp(score - top));
  const total = weights.reduce((a, b) => a + b, 0);
  return new Node(state, actions, weights.map((weight) => weight / total), value);
}

/** Runs one simulation: walk down, add one position, pass its value back up. */
function simulate(network, root) {
  const path = [];
  let node = root;
  while (node.actions.length > 0) {
    const index = node.bestIndex();
    path.push([node, index]);
    if (node.children[index] === null) {
      node.children[index] = expand(network, applyAction(node.state, node.actions[index]));
      node = node.children[index];
      break;
    }
    node = node.children[index];
  }
  let { value } = node;
  for (const [parent, index] of path.reverse()) {
    value = -value;
    parent.visits[index] += 1;
    parent.totals[index] += value;
    parent.count += 1;
    parent.sum += value;
  }
}

/**
 * Searches a position and reports what the AI thinks about it.
 * @param {import("./network.js").Network} network Network of the chosen stage.
 * @param {object} state Unfinished position.
 * @param {number} simulations Positions to look at.
 * @returns {{action: number, shares: [number, number][], winChance: number}} Best action,
 * share of attention per action and the chance to win for the player to move.
 */
export function search(network, state, simulations) {
  const root = expand(network, state);
  for (let i = 0; i < simulations; i += 1) simulate(network, root);
  let best = 0;
  const strength = (i) => root.visits[i] + root.priors[i];
  root.actions.forEach((_, i) => { if (strength(i) > strength(best)) best = i; });
  const share = (i) => (root.count ? root.visits[i] / root.count : root.priors[i]);
  const shares = root.actions.map((action, i) => [action, share(i)]).filter(([, s]) => s > 0);
  return { action: root.actions[best], shares, winChance: (root.mean + 1) / 2 };
}

/** Scores a position for the player to move by path lengths and walls in hand. */
function judge(state) {
  if (state.winner === DRAW) return 0;
  if (state.winner !== NO_WINNER) return state.ply - 1000;
  const me = state.toMove;
  const distances = distancesToGoal(state);
  const walls = state.wallsLeft[me] - state.wallsLeft[1 - me];
  return distances[1 - me] - distances[me] + 0.5 + 0.4 * walls;
}

/** Searches all lines up to a depth, skipping those that cannot matter. */
function negamax(state, depth, alpha, beta) {
  if (depth === 0 || state.winner !== NO_WINNER) return judge(state);
  let best = -Infinity;
  for (const action of legalActions(state)) {
    const score = -negamax(applyAction(state, action), depth - 1, -beta, -Math.max(alpha, best));
    best = Math.max(best, score);
    if (best >= beta) break;
  }
  return best;
}

/**
 * Chooses a move with the hand-written look-ahead bot.
 * @param {object} state Unfinished position.
 * @param {number} depth Moves to look ahead.
 * @returns {number} Action number.
 */
export function lookahead(state, depth) {
  const order = legalActions(state).map((action) => [isWall(action), Math.random(), action]);
  order.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  let best = order[0][2];
  let bestScore = -Infinity;
  for (const [, , action] of order) {
    const score = -negamax(applyAction(state, action), depth - 1, -Infinity, -bestScore);
    if (score > bestScore) [best, bestScore] = [action, score];
  }
  return best;
}
