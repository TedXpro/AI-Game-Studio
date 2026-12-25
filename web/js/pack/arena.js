/**
 * @file The hunting game's rules. Mirrors Assets/Scripts/Core/Sim in 04_unity_pack_hunters.
 */

import { createRandom } from "../drone/arena.js";

export const RULES = Object.freeze({
  width: 38, height: 24, hunters: 3, pillars: 6, relics: 2, relicsToWin: 10,
  bodyRadius: 0.45, relicRadius: 0.5, runnerSpeed: 6, hunterSpeed: 4.6,
  dashSpeed: 15, dashTicks: 8, dashPauseTicks: 125, responsiveness: 9,
  spawnDistance: 9, tick: 0.02, ticksPerDecision: 5, maxTicks: 3000,
});
export const DIRECTIONS = [[0, 0], ...Array.from({ length: 8 }, (_, i) =>
  [Math.cos((i * Math.PI) / 4), Math.sin((i * Math.PI) / 4)])];

export const distance = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

/** Returns a vector scaled to length one, or zero for a zero vector. */
function normalized([x, y]) {
  const length = Math.hypot(x, y);
  return length > 1e-6 ? [x / length, y / length] : [0, 0];
}

/** One round: a runner collects relics while the pack hunts it. */
export class HuntArena {
  /** @param {number} seed Seed of the arena layout. */
  constructor(seed) {
    this.random = createRandom(seed);
    this.pillars = [];
    this.placePillars();
    this.runner = { position: this.freePoint(), velocity: [0, 0] };
    this.hunters = Array.from({ length: RULES.hunters }, () =>
      ({ position: this.pointAwayFromRunner(RULES.spawnDistance), velocity: [0, 0] }));
    this.relics = Array.from({ length: RULES.relics }, () => this.pointAwayFromRunner(4));
    this.collected = 0;
    this.ticks = 0;
    this.dashEnd = 0;
    this.dashReady = 0;
    this.outcome = "Running";
  }

  /** Returns a random number between two bounds. */
  between(low, high) {
    return low + (high - low) * this.random();
  }

  /** Share of the dash that has recharged, from 0 to 1. */
  get dashCharge() {
    return Math.min(1, Math.max(0, 1 - (this.dashReady - this.ticks) / RULES.dashPauseTicks));
  }

  /** True while the runner dashes. */
  get dashing() {
    return this.ticks < this.dashEnd;
  }

  /** Scatters pillars with room to pass between them. */
  placePillars() {
    for (let attempt = 0; attempt < 400 && this.pillars.length < RULES.pillars; attempt += 1) {
      const radius = this.between(1, 1.9);
      const margin = radius + 2.2;
      const center = [
        this.between(margin, RULES.width - margin), this.between(margin, RULES.height - margin),
      ];
      if (this.hasRoom(center, margin)) this.pillars.push({ center, radius });
    }
  }

  /** Tells whether a point keeps its distance from all pillars. */
  hasRoom(point, clearance) {
    return this.pillars.every(({ center, radius }) => distance(center, point) >= radius + clearance);
  }

  /** Finds a random point where a character or relic fits. */
  freePoint() {
    let point = [0, 0];
    for (let attempt = 0; attempt < 100; attempt += 1) {
      point = [this.between(1.2, RULES.width - 1.2), this.between(1.2, RULES.height - 1.2)];
      if (this.hasRoom(point, 1.2)) break;
    }
    return point;
  }

  /** Finds a free point at some distance from the runner. */
  pointAwayFromRunner(wanted) {
    let point = this.freePoint();
    for (let i = 0; i < 50 && distance(point, this.runner.position) < wanted; i += 1) {
      point = this.freePoint();
    }
    return point;
  }

  /**
   * Advances one physics tick.
   * @param {number[]} runnerWish Wanted direction of the runner.
   * @param {number[][]} hunterWishes Wanted direction of every hunter.
   * @param {boolean} dash Starts a dash if it has recharged.
   */
  tick(runnerWish, hunterWishes, dash = false) {
    if (this.outcome !== "Running") return;
    this.moveRunner(runnerWish, dash);
    this.hunters.forEach((hunter, i) => this.move(hunter, hunterWishes[i], RULES.hunterSpeed));
    this.separateHunters();
    this.collectRelics();
    this.ticks += 1;
    this.updateOutcome();
  }

  /** Moves the runner, either dashing or walking. */
  moveRunner(wish, dash) {
    const { runner } = this;
    if (dash && this.ticks >= this.dashReady && Math.hypot(...wish) > 0.1) {
      runner.velocity = normalized(wish).map((v) => v * RULES.dashSpeed);
      this.dashEnd = this.ticks + RULES.dashTicks;
      this.dashReady = this.ticks + RULES.dashPauseTicks;
    }
    if (this.dashing) this.advance(runner);
    else this.move(runner, wish, RULES.runnerSpeed);
  }

  /** Steers a body towards its wanted velocity. */
  move(body, wish, speed) {
    const blend = Math.min(1, RULES.responsiveness * RULES.tick);
    const shrink = Math.max(1, Math.hypot(...wish));
    body.velocity = body.velocity.map((v, i) => v + ((wish[i] / shrink) * speed - v) * blend);
    this.advance(body);
  }

  /** Applies the velocity of a body for one tick. */
  advance(body) {
    body.position = this.keepInside(body.position.map((p, i) => p + body.velocity[i] * RULES.tick));
  }

  /** Pushes a point out of pillars and back into the arena. */
  keepInside(point) {
    let position = point;
    for (const { center, radius } of this.pillars) {
      const reach = radius + RULES.bodyRadius;
      if (distance(position, center) < reach) {
        const away = normalized([position[0] - center[0], position[1] - center[1]]);
        position = [center[0] + away[0] * reach, center[1] + away[1] * reach];
      }
    }
    const r = RULES.bodyRadius;
    return [
      Math.min(RULES.width - r, Math.max(r, position[0])),
      Math.min(RULES.height - r, Math.max(r, position[1])),
    ];
  }

  /** Pushes overlapping hunters apart. */
  separateHunters() {
    const { hunters } = this;
    for (let i = 0; i < hunters.length; i += 1) {
      for (let j = i + 1; j < hunters.length; j += 1) {
        const [a, b] = [hunters[i], hunters[j]];
        const overlap = 2 * RULES.bodyRadius - distance(a.position, b.position);
        if (overlap <= 0) continue;
        const away = normalized([b.position[0] - a.position[0], b.position[1] - a.position[1]]);
        const push = away.map((v) => v * overlap * 0.5);
        a.position = this.keepInside([a.position[0] - push[0], a.position[1] - push[1]]);
        b.position = this.keepInside([b.position[0] + push[0], b.position[1] + push[1]]);
      }
    }
  }

  /** Counts touched relics and moves them somewhere else. */
  collectRelics() {
    this.relics.forEach((relic, i) => {
      if (distance(relic, this.runner.position) > RULES.bodyRadius + RULES.relicRadius) return;
      this.collected += 1;
      this.relics[i] = this.pointAwayFromRunner(6);
    });
  }

  /** Checks whether the round has ended. */
  updateOutcome() {
    const caught = this.hunters.some(({ position }) =>
      distance(position, this.runner.position) <= 2 * RULES.bodyRadius);
    if (caught) this.outcome = "Caught";
    else if (this.collected >= RULES.relicsToWin) this.outcome = "Escaped";
    else if (this.ticks >= RULES.maxTicks) this.outcome = "TimeUp";
  }
}
