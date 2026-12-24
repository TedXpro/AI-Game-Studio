/**
 * @file Everyone who can fly: the trained network, the hand-written rules and the keyboard.
 */

import { ACTIONS, ARENA, wrapAngle } from "./arena.js";
import { OBSERVATION_SIZE } from "./sensors.js";

const HIDDEN = 160;
const ACTION_COUNT = 6;

/** Splits a flat weight file into named layers. */
function readLayers(weights) {
  let offset = 0;
  const take = (size) => weights.subarray(offset, (offset += size));
  const block = (inputs) => ({
    inputs, weight: take(inputs * HIDDEN), bias: take(HIDDEN), gain: take(HIDDEN), shift: take(HIDDEN),
  });
  return {
    trunk: [block(OBSERVATION_SIZE), block(HIDDEN)],
    value: { weight: take(HIDDEN), bias: take(1) },
    advantage: { weight: take(HIDDEN * ACTION_COUNT), bias: take(ACTION_COUNT) },
    used: offset,
  };
}

/** Multiplies a row of weights with the input and adds the bias. */
function linear(weight, bias, input, row) {
  let sum = bias[row];
  const start = row * input.length;
  for (let i = 0; i < input.length; i += 1) sum += weight[start + i] * input[i];
  return sum;
}

/** Applies one hidden layer: linear, layer normalization, ReLU. */
function hiddenLayer({ weight, bias, gain, shift }, input) {
  const output = new Float64Array(HIDDEN);
  for (let row = 0; row < HIDDEN; row += 1) output[row] = linear(weight, bias, input, row);
  const mean = output.reduce((a, b) => a + b, 0) / HIDDEN;
  const variance = output.reduce((a, b) => a + (b - mean) ** 2, 0) / HIDDEN;
  const scale = 1 / Math.sqrt(variance + 1e-5);
  return output.map((v, i) => Math.max(0, (v - mean) * scale * gain[i] + shift[i]));
}

/** The dueling Q-network trained in PyTorch, keeping each choice for a few ticks. */
export class NetworkPilot {
  /**
   * @param {Float32Array} weights Contents of a drone_stageN.bin file.
   * @param {number} actionHold Ticks each chosen action is kept.
   */
  constructor(weights, actionHold) {
    this.layers = readLayers(weights);
    if (this.layers.used !== weights.length) throw new Error("Unexpected weight file size");
    this.actionHold = actionHold;
    this.reset();
  }

  /** Forgets the held action at the start of a run. */
  reset() {
    this.ticksLeft = 0;
    this.action = ACTIONS.COAST;
  }

  /** Scores all six actions for an observation. */
  qValues(observation) {
    const features = this.layers.trunk.reduce((input, layer) => hiddenLayer(layer, input), observation);
    const value = linear(this.layers.value.weight, this.layers.value.bias, features, 0);
    const advantages = Array.from({ length: ACTION_COUNT }, (_, row) =>
      linear(this.layers.advantage.weight, this.layers.advantage.bias, features, row));
    const mean = advantages.reduce((a, b) => a + b, 0) / ACTION_COUNT;
    return advantages.map((advantage) => value + advantage - mean);
  }

  /** Returns the held action, choosing a new one when the hold is over. */
  choose(observation) {
    if (this.ticksLeft === 0) {
      const scores = this.qValues(observation);
      this.action = scores.indexOf(Math.max(...scores));
      this.ticksLeft = this.actionHold;
    }
    this.ticksLeft -= 1;
    return this.action;
  }
}

/** The hand-written pilot from src/ai/rule_based_pilot.py. */
export class RulePilot {
  constructor() {
    this.angles = Array.from({ length: ARENA.rays }, (_, i) => {
      const angle = wrapAngle((i * 2 * Math.PI) / ARENA.rays);
      return angle === Math.PI ? -Math.PI : angle;
    });
  }

  /** Has nothing to forget between runs. */
  reset() {}

  /** Escapes from close danger, brakes for obstacles ahead, otherwise chases a core. */
  choose(observation) {
    const distances = this.angles.map((_, i) =>
      (1 - Math.max(observation[i * 3], observation[i * 3 + 1])) * ARENA.range);
    const nearest = distances.indexOf(Math.min(...distances));
    if (distances[nearest] < 60) {
      if (Math.abs(this.angles[nearest]) > Math.PI / 2) return ACTIONS.THRUST;
      return this.angles[nearest] >= 0 ? ACTIONS.LEFT : ACTIONS.RIGHT;
    }
    const ahead = distances.filter((_, i) => Math.abs(this.angles[i]) <= 0.6);
    if (Math.min(...ahead) < 100) return this.clearerSide(distances);
    return this.chase(observation);
  }

  /** Turns towards the side with more average free space. */
  clearerSide(distances) {
    const mean = (sign) => {
      const side = distances.filter((_, i) =>
        this.angles[i] * sign > 0 && this.angles[i] * sign < Math.PI / 2);
      return side.reduce((a, b) => a + b, 0) / side.length;
    };
    return mean(1) >= mean(-1) ? ACTIONS.RIGHT : ACTIONS.LEFT;
  }

  /** Thrusts towards the nearest core, turning while it is off target. */
  chase(observation) {
    const bearing = Math.atan2(observation[OBSERVATION_SIZE - 2], observation[OBSERVATION_SIZE - 3]);
    if (Math.abs(bearing) <= 0.12) return ACTIONS.THRUST;
    if (Math.abs(bearing) > Math.PI / 2) return bearing > 0 ? ACTIONS.RIGHT : ACTIONS.LEFT;
    return bearing > 0 ? ACTIONS.THRUST_RIGHT : ACTIONS.THRUST_LEFT;
  }
}

/** Reads the player's held controls. */
export class HumanPilot {
  constructor() {
    this.held = { left: false, right: false, thrust: false };
  }

  /** Keeps the held keys, because the player may already be pressing one. */
  reset() {}

  /** Combines the held controls into one of the six actions. */
  choose() {
    const { left, right, thrust } = this.held;
    if (left === right) return thrust ? ACTIONS.THRUST : ACTIONS.COAST;
    if (left) return thrust ? ACTIONS.THRUST_LEFT : ACTIONS.LEFT;
    return thrust ? ACTIONS.THRUST_RIGHT : ACTIONS.RIGHT;
  }
}
