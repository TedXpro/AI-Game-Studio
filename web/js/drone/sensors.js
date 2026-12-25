/**
 * @file The drone's 32 sensor rays and the 133 numbers it sees. Mirrors src/sim/raycast.py.
 */

import { ARENA } from "./arena.js";

export const HIT = Object.freeze({ NONE: 0, WALL: 1, HAZARD: 2, CORE: 3 });
export const OBSERVATION_SIZE = ARENA.rays * 4 + 5;

/** Distance along a ray to the surrounding walls. */
function wallDistance([x, y], dx, dy) {
  const tx = dx > 1e-8 ? (ARENA.width - x) / dx : dx < -1e-8 ? -x / dx : Infinity;
  const ty = dy > 1e-8 ? (ARENA.height - y) / dy : dy < -1e-8 ? -y / dy : Infinity;
  return Math.max(0, Math.min(tx, ty));
}

/** Distance along a ray to the nearest circle, or Infinity on a miss. */
function circleDistance([x, y], dx, dy, circles, radius) {
  let nearest = Infinity;
  for (const [cx, cy] of circles) {
    const rx = cx - x;
    const ry = cy - y;
    const along = dx * rx + dy * ry;
    const squared = rx * rx + ry * ry;
    const inside = squared <= radius * radius;
    const aside = squared - along * along;
    if (aside > radius * radius) continue;
    const half = Math.sqrt(Math.max(0, radius * radius - aside));
    const entry = inside ? 0 : along - half;
    if (along + half >= 0 && entry >= 0) nearest = Math.min(nearest, entry);
  }
  return nearest;
}

/**
 * Casts all rays, starting at the drone's nose and going clockwise on screen.
 * @param {import("./arena.js").Arena} arena Current room.
 * @returns {{distance: number, hit: number, end: number[]}[]} One reading per ray.
 */
export function castRays(arena) {
  return Array.from({ length: ARENA.rays }, (_, i) => {
    const angle = arena.heading + (i * 2 * Math.PI) / ARENA.rays;
    const dx = Math.cos(angle);
    const dy = Math.sin(angle);
    const candidates = [
      [wallDistance(arena.position, dx, dy), HIT.WALL],
      [circleDistance(arena.position, dx, dy, arena.hazards, ARENA.hazardRadius), HIT.HAZARD],
      [circleDistance(arena.position, dx, dy, arena.cores, ARENA.coreRadius), HIT.CORE],
    ];
    let distance = ARENA.range;
    let hit = HIT.NONE;
    for (const [candidate, type] of candidates) {
      if (candidate < distance) [distance, hit] = [candidate, type];
    }
    const end = [arena.position[0] + dx * distance, arena.position[1] + dy * distance];
    return { distance, hit, end };
  });
}

/** Turns ray readings into closeness values for walls and mines only. */
export function dangerOf(rays) {
  return rays.map(({ distance, hit }) =>
    (hit === HIT.WALL || hit === HIT.HAZARD ? Math.min(1, Math.max(0, 1 - distance / ARENA.range)) : 0));
}

/** Direction and distance of the nearest core as seen from the drone. */
function coreFeatures(arena) {
  const [x, y] = arena.position;
  const offsets = arena.cores.map(([cx, cy]) => [cx - x, cy - y, Math.hypot(cx - x, cy - y)]);
  const [dx, dy, distance] = offsets.reduce((a, b) => (b[2] < a[2] ? b : a));
  if (distance < 1e-6) return [1, 0, 0];
  const cos = Math.cos(arena.heading);
  const sin = Math.sin(arena.heading);
  const diagonal = Math.hypot(ARENA.width, ARENA.height);
  return [
    (dx * cos + dy * sin) / distance, (-dx * sin + dy * cos) / distance,
    Math.min(1, distance / diagonal),
  ];
}

/** Senses the room and remembers the previous sweep to measure closing speeds. */
export class Sensors {
  /** @param {import("./arena.js").Arena} arena Room to sense. */
  constructor(arena) {
    this.arena = arena;
    this.rays = castRays(arena);
    this.previousDanger = dangerOf(this.rays);
    this.observation = this.encode();
  }

  /** Takes a new reading after the room has advanced. */
  update() {
    this.rays = castRays(this.arena);
    this.observation = this.encode();
    this.previousDanger = dangerOf(this.rays);
  }

  /** Builds the observation in the order the network was trained on. */
  encode() {
    const { arena, rays, previousDanger } = this;
    const count = ARENA.rays;
    const values = new Float32Array(OBSERVATION_SIZE);
    const danger = dangerOf(rays);
    rays.forEach(({ distance, hit }, i) => {
      if (hit !== HIT.NONE) values[i * 3 + hit - 1] = Math.max(0, 1 - distance / ARENA.range);
      values[count * 3 + i] = Math.min(1, Math.max(-1, (danger[i] - previousDanger[i]) * 15));
    });
    const cos = Math.cos(arena.heading);
    const sin = Math.sin(arena.heading);
    const [vx, vy] = arena.velocity;
    values.set([
      (vx * cos + vy * sin) / ARENA.maxSpeed, (-vx * sin + vy * cos) / ARENA.maxSpeed,
      ...coreFeatures(arena),
    ], count * 4);
    return values;
  }
}
