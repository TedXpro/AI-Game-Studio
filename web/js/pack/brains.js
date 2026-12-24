/**
 * @file What the hunters sense and how they decide. Mirrors Assets/Scripts/Core/Ai.
 */

import { DIRECTIONS, distance, RULES } from "./arena.js";

const RAY_RANGE = 8;

/** Measures the free distance from a point in a direction. */
export function freeDistance(arena, [x, y], [dx, dy], range) {
  const wall = (position, direction, size) =>
    (Math.abs(direction) < 1e-5 ? Infinity : ((direction > 0 ? size : 0) - position) / direction);
  let nearest = Math.min(range, wall(x, dx, RULES.width), wall(y, dy, RULES.height));
  for (const { center, radius } of arena.pillars) {
    const [ox, oy] = [center[0] - x, center[1] - y];
    const along = ox * dx + oy * dy;
    const aside = ox * ox + oy * oy - along * along;
    if (along > 0 && aside < radius * radius) {
      nearest = Math.min(nearest, along - Math.sqrt(radius * radius - aside));
    }
  }
  return Math.max(0, nearest);
}

/** Lists the numbers one hunter sees, in the order its network was trained on. */
export function observe(arena, self) {
  const own = arena.hunters[self];
  const offset = (point) => [
    (point[0] - own.position[0]) / 12, (point[1] - own.position[1]) / 12,
  ];
  const relative = (body) => [
    ...offset(body.position), body.velocity[0] / 6, body.velocity[1] / 6,
  ];
  const byDistance = (a, b) => distance(a, own.position) - distance(b, own.position);
  const mates = arena.hunters.filter((_, i) => i !== self)
    .sort((a, b) => byDistance(a.position, b.position));
  return Float32Array.from([
    (2 * own.position[0]) / RULES.width - 1, (2 * own.position[1]) / RULES.height - 1,
    own.velocity[0] / 6, own.velocity[1] / 6,
    ...relative(arena.runner), ...mates.flatMap(relative),
    ...DIRECTIONS.slice(1).map((d) => freeDistance(arena, own.position, d, RAY_RANGE) / RAY_RANGE),
    ...[...arena.relics].sort(byDistance).flatMap(offset),
  ]);
}

/** The network all hunters share, read from the same file the C# game uses. */
export class TrainedPack {
  /** @param {ArrayBuffer} buffer Contents of a .bytes policy file. */
  constructor(buffer) {
    const view = new DataView(buffer);
    if (view.getInt32(0, true) !== 0x4b434150) throw new Error("This is not a policy file");
    this.iteration = view.getInt32(4, true);
    const count = view.getInt32(8, true);
    this.sizes = Array.from({ length: count }, (_, i) => view.getInt32(12 + 4 * i, true));
    this.weights = new Float32Array(buffer.slice(12 + 4 * count));
  }

  /** Scores all nine moves for one observation. */
  scores(observation) {
    let values = observation;
    let at = 0;
    this.sizes.slice(1).forEach((size, layer) => {
      const inputs = values.length;
      const output = new Float64Array(size);
      for (let out = 0; out < size; out += 1) {
        let sum = this.weights[at + inputs * size + out];
        for (let i = 0; i < inputs; i += 1) sum += values[i] * this.weights[at + i * size + out];
        output[out] = layer < this.sizes.length - 2 ? Math.tanh(sum) : sum;
      }
      at += (inputs + 1) * size;
      values = output;
    });
    return values;
  }

  /** Chooses a move for every hunter. */
  decide(arena) {
    return arena.hunters.map((_, i) => {
      const scores = this.scores(observe(arena, i));
      return scores.indexOf(Math.max(...scores));
    });
  }
}

/** The usual game enemy: every hunter runs straight at the player and around pillars. */
export class DirectPack {
  /** Chooses the free move that leads best towards the runner for every hunter. */
  decide(arena) {
    return arena.hunters.map(({ position }) => {
      const target = arena.runner.position;
      const gap = distance(position, target);
      if (gap < 0.2) return 0;
      const needed = Math.min(1.6, gap);
      const scores = DIRECTIONS.slice(1).map((direction) => {
        const free = freeDistance(arena, position, direction, needed + 0.6) - 0.6;
        const towards = (direction[0] * (target[0] - position[0])
          + direction[1] * (target[1] - position[1])) / gap;
        return towards - (1.5 * Math.max(0, needed - free)) / needed;
      });
      return 1 + scores.indexOf(Math.max(...scores));
    });
  }
}
