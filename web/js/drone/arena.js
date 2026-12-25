/**
 * @file Drone physics, mines and energy cores. Mirrors src/sim/entities.py and arena_env.py.
 */

export const ARENA = Object.freeze({
  width: 800, height: 600, agentRadius: 14, hazardRadius: 16, coreRadius: 12,
  hazards: 5, cores: 3, hazardSpeed: 1.75, thrust: 0.85, drag: 0.84, turnRate: 0.18,
  maxSpeed: 5, rays: 32, range: 350, maxSteps: 1000,
});

export const ACTIONS = Object.freeze({
  COAST: 0, THRUST: 1, LEFT: 2, RIGHT: 3, THRUST_LEFT: 4, THRUST_RIGHT: 5,
});

/**
 * Creates a small seeded random generator, so both racers get the same room.
 * @param {number} seed Any integer.
 * @returns {() => number} Function returning numbers in [0, 1).
 */
export function createRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/** Wraps an angle into (-pi, pi]. */
export function wrapAngle(angle) {
  const full = 2 * Math.PI;
  const wrapped = ((((angle + Math.PI) % full) + full) % full) - Math.PI;
  return wrapped === -Math.PI ? Math.PI : wrapped;
}

/** A room with one drone, moving mines and cores that reappear when collected. */
export class Arena {
  /** @param {number} seed Seed of the room layout. */
  constructor(seed) {
    this.random = createRandom(seed);
    this.position = [ARENA.width / 2, ARENA.height / 2];
    this.velocity = [0, 0];
    this.heading = this.between(-Math.PI, Math.PI);
    this.hazards = [];
    this.hazardVelocities = [];
    this.cores = [];
    this.steps = 0;
    this.collected = 0;
    this.crashed = false;
    this.spawnHazards();
    this.spawnCores();
  }

  /** Returns a random number between two bounds. */
  between(low, high) {
    return low + (high - low) * this.random();
  }

  /** True once the drone has crashed or lasted the full run. */
  get finished() {
    return this.crashed || this.steps >= ARENA.maxSteps;
  }

  /** Finds a random point that keeps its distance from all given points. */
  safePoint(margin, avoid, clearance) {
    let point = [0, 0];
    for (let attempt = 0; attempt < 100; attempt += 1) {
      point = [
        this.between(margin, ARENA.width - margin),
        this.between(margin, ARENA.height - margin),
      ];
      const [x, y] = point;
      if (avoid.every((other) => Math.hypot(other[0] - x, other[1] - y) >= clearance)) break;
    }
    return point;
  }

  /** Places the mines and gives each one a random direction. */
  spawnHazards() {
    for (let i = 0; i < ARENA.hazards; i += 1) {
      this.hazards.push(
        this.safePoint(ARENA.hazardRadius + 20, [this.position, ...this.hazards], 130),
      );
      const angle = this.between(-Math.PI, Math.PI);
      this.hazardVelocities.push([
        Math.cos(angle) * ARENA.hazardSpeed, Math.sin(angle) * ARENA.hazardSpeed,
      ]);
    }
  }

  /** Places the first cores. */
  spawnCores() {
    for (let i = 0; i < ARENA.cores; i += 1) {
      const avoid = [this.position, ...this.hazards, ...this.cores];
      this.cores.push(this.safePoint(ARENA.coreRadius + 64, avoid, 90));
    }
  }

  /**
   * Advances the room by one tick.
   * @param {number} action One of ACTIONS.
   */
  step(action) {
    this.moveDrone(action);
    this.moveHazards();
    this.steps += 1;
    this.crashed = this.touchesWall() || this.touching(this.hazards, ARENA.hazardRadius).length > 0;
    if (!this.crashed) this.collectCores();
  }

  /** Applies turning, thrust and drag. */
  moveDrone(action) {
    const { THRUST, LEFT, RIGHT, THRUST_LEFT, THRUST_RIGHT } = ACTIONS;
    const thrust = [THRUST, THRUST_LEFT, THRUST_RIGHT].includes(action) ? ARENA.thrust : 0;
    const right = Number([RIGHT, THRUST_RIGHT].includes(action));
    const left = Number([LEFT, THRUST_LEFT].includes(action));
    this.heading = wrapAngle(this.heading + (right - left) * ARENA.turnRate);
    let vx = (this.velocity[0] + Math.cos(this.heading) * thrust) * ARENA.drag;
    let vy = (this.velocity[1] + Math.sin(this.heading) * thrust) * ARENA.drag;
    const excess = Math.max(1, Math.hypot(vx, vy) / ARENA.maxSpeed);
    vx /= excess;
    vy /= excess;
    this.velocity = [vx, vy];
    this.position = [this.position[0] + vx, this.position[1] + vy];
  }

  /** Moves the mines and bounces them off the walls. */
  moveHazards() {
    const limits = [ARENA.width - ARENA.hazardRadius, ARENA.height - ARENA.hazardRadius];
    this.hazards.forEach((hazard, i) => {
      for (const axis of [0, 1]) {
        const moved = hazard[axis] + this.hazardVelocities[i][axis];
        hazard[axis] = Math.min(Math.max(moved, ARENA.hazardRadius), limits[axis]);
        if (hazard[axis] !== moved) this.hazardVelocities[i][axis] *= -1;
      }
    });
  }

  /** Tells whether the drone touches one of the four walls. */
  touchesWall() {
    const [x, y] = this.position;
    const r = ARENA.agentRadius;
    return x <= r || x >= ARENA.width - r || y <= r || y >= ARENA.height - r;
  }

  /** Lists the indices of circles that overlap the drone. */
  touching(circles, radius) {
    const reach = ARENA.agentRadius + radius;
    const [x, y] = this.position;
    return circles.flatMap((c, i) => ((c[0] - x) ** 2 + (c[1] - y) ** 2 <= reach * reach ? [i] : []));
  }

  /** Counts touched cores and moves them to new places. */
  collectCores() {
    for (const index of this.touching(this.cores, ARENA.coreRadius)) {
      const others = this.cores.filter((_, i) => i !== index);
      const avoid = [this.position, ...this.hazards, ...others];
      this.cores[index] = this.safePoint(ARENA.coreRadius + 64, avoid, 90);
      this.collected += 1;
    }
  }
}
