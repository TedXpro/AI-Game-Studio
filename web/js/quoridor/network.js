/**
 * @file The policy-value network in plain JavaScript. Mirrors src/ai/policy_value_net.py.
 */

import { ACTIONS, CELLS, EDGES, MAX_PLIES, SIZE, SLOTS, WALLS } from "./rules.js";

const PLANES = 7;
const WIDE = SIZE + 2;

/** Encodes a position from the side of the player to move, who always plays upwards. */
export function encode(state) {
  const planes = new Float32Array(PLANES * CELLS);
  const me = state.toMove;
  const turned = me === 1;
  const place = (cell) => (turned ? CELLS - 1 - cell : cell);
  planes[place(state.pawns[me])] = 1;
  planes[CELLS + place(state.pawns[1 - me])] = 1;
  const south = EDGES.south & ~state.openSouth;
  const east = EDGES.east & ~state.openEast;
  for (let cell = 0; cell < CELLS; cell += 1) {
    if ((south >> cell) & 1) planes[2 * CELLS + (turned ? place(cell) - SIZE : cell)] = 1;
    if ((east >> cell) & 1) planes[3 * CELLS + (turned ? place(cell) - 1 : cell)] = 1;
  }
  planes.fill(state.wallsLeft[me] / WALLS, 4 * CELLS, 5 * CELLS);
  planes.fill(state.wallsLeft[1 - me] / WALLS, 5 * CELLS, 6 * CELLS);
  planes.fill(state.ply / MAX_PLIES, 6 * CELLS, 7 * CELLS);
  return planes;
}

/** Converts an action between the real board and the mover's point of view. */
export function viewedAction(action, turned) {
  if (!turned) return action;
  if (action < CELLS) return CELLS - 1 - action;
  const index = action - CELLS;
  const start = index < SLOTS ? 0 : SLOTS;
  return CELLS + start + (SLOTS - 1 - (index - start));
}

/** Copies feature maps into larger ones with a border of zeros. */
function pad(input, channels) {
  const padded = new Float32Array(channels * WIDE * WIDE);
  for (let channel = 0; channel < channels; channel += 1) {
    for (let row = 0; row < SIZE; row += 1) {
      const from = channel * CELLS + row * SIZE;
      const to = (channel * WIDE + row + 1) * WIDE + 1;
      for (let col = 0; col < SIZE; col += 1) padded[to + col] = input[from + col];
    }
  }
  return padded;
}

/** Adds one 3x3 filter over one padded input map to an output map. */
function addFiltered(output, start, x, corner, w, at) {
  const a = w[at], b = w[at + 1], c = w[at + 2];
  const d = w[at + 3], e = w[at + 4], f = w[at + 5];
  const g = w[at + 6], h = w[at + 7], k = w[at + 8];
  for (let row = 0; row < SIZE; row += 1) {
    const top = corner + row * WIDE;
    const middle = top + WIDE;
    const bottom = middle + WIDE;
    for (let col = 0; col < SIZE; col += 1) {
      output[start + row * SIZE + col] +=
        a * x[top + col] + b * x[top + col + 1] + c * x[top + col + 2]
        + d * x[middle + col] + e * x[middle + col + 1] + f * x[middle + col + 2]
        + g * x[bottom + col] + h * x[bottom + col + 1] + k * x[bottom + col + 2];
    }
  }
}

/** Runs a 3x3 convolution that keeps the board size. */
function convolve(input, { weight, bias, inputs, outputs }) {
  const output = new Float32Array(outputs * CELLS);
  const padded = pad(input, inputs);
  for (let out = 0; out < outputs; out += 1) {
    const start = out * CELLS;
    output.fill(bias[out], start, start + CELLS);
    for (let channel = 0; channel < inputs; channel += 1) {
      const corner = channel * WIDE * WIDE;
      addFiltered(output, start, padded, corner, weight, (out * inputs + channel) * 9);
    }
  }
  return output;
}

/** Runs a 1x1 convolution, which mixes the channels of every cell. */
function mix(input, { weight, bias, inputs, outputs }) {
  const output = new Float32Array(outputs * CELLS);
  for (let out = 0; out < outputs; out += 1) {
    for (let cell = 0; cell < CELLS; cell += 1) {
      let sum = bias[out];
      for (let i = 0; i < inputs; i += 1) sum += weight[out * inputs + i] * input[i * CELLS + cell];
      output[out * CELLS + cell] = sum;
    }
  }
  return output;
}

/** Applies a fully connected layer. */
function dense(input, { weight, bias }) {
  return Float32Array.from(bias, (sum, row) => {
    for (let i = 0; i < input.length; i += 1) sum += weight[row * input.length + i] * input[i];
    return sum;
  });
}

/** Replaces negative numbers with zero, in place. */
function relu(values) {
  for (let i = 0; i < values.length; i += 1) if (values[i] < 0) values[i] = 0;
  return values;
}

/** Suggests moves and predicts the winner of a position. */
export class Network {
  /**
   * @param {Float32Array} weights Contents of a quoridor_stageN.bin file.
   * @param {{channels: number, blocks: number}} shape Layer sizes.
   */
  constructor(weights, { channels, blocks }) {
    let offset = 0;
    const take = (size) => weights.subarray(offset, (offset += size));
    const conv = (inputs, outputs, kernel) => ({
      inputs, outputs, weight: take(inputs * outputs * kernel * kernel), bias: take(outputs),
    });
    const linear = (inputs, outputs) => ({ weight: take(inputs * outputs), bias: take(outputs) });
    this.entry = conv(PLANES, channels, 3);
    this.blocks = Array.from({ length: blocks }, () => [
      conv(channels, channels, 3), conv(channels, channels, 3),
    ]);
    this.policy = [conv(channels, 8, 1), linear(8 * CELLS, ACTIONS)];
    this.value = [conv(channels, 4, 1), linear(4 * CELLS, 64), linear(64, 1)];
    if (offset !== weights.length) throw new Error("Unexpected weight file size");
  }

  /**
   * Evaluates one position.
   * @param {Float32Array} planes Encoded position.
   * @returns {{logits: Float32Array, value: number}} Move scores and expected result.
   */
  evaluate(planes) {
    let features = relu(convolve(planes, this.entry));
    for (const [first, second] of this.blocks) {
      const change = convolve(relu(convolve(features, first)), second);
      for (let i = 0; i < change.length; i += 1) change[i] += features[i];
      features = relu(change);
    }
    const logits = dense(relu(mix(features, this.policy[0])), this.policy[1]);
    const hidden = relu(dense(relu(mix(features, this.value[0])), this.value[1]));
    return { logits, value: Math.tanh(dense(hidden, this.value[2])[0]) };
  }
}
