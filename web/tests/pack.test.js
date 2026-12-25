/**
 * @file Compares the browser version of the hunting game with steps recorded from C#.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { DIRECTIONS, distance, HuntArena, RULES } from "../js/pack/arena.js";
import { DirectPack, observe, TrainedPack } from "../js/pack/brains.js";

const file = (path) => new URL(`../${path}`, import.meta.url);
const steps = JSON.parse(readFileSync(file("tests/pack_steps.json"), "utf8"));

/** Loads a policy the same way the page does. */
function loadPack(stage) {
  const bytes = readFileSync(file(`models/pack_stage${stage}.bytes`));
  return new TrainedPack(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.length));
}

/** Rebuilds a recorded arena. */
function restore(step) {
  const arena = new HuntArena(0);
  const [runner, ...hunters] = step.BodiesBefore.map(([x, y, vx, vy]) =>
    ({ position: [x, y], velocity: [vx, vy] }));
  const pillars = step.Pillars.map(([x, y, radius]) => ({ center: [x, y], radius }));
  return Object.assign(arena, { runner, hunters, pillars, relics: step.Relics });
}

/** Checks that two number lists agree within a tolerance. */
function assertClose(actual, expected, tolerance) {
  assert.equal(actual.length, expected.length);
  expected.forEach((value, i) => assert.ok(Math.abs(actual[i] - value) <= tolerance,
    `${i}: ${actual[i]} instead of ${value}`));
}

test("every recorded step gives the same senses, scores, decisions and motion", () => {
  const pack = loadPack(4);
  for (const step of steps) {
    const arena = restore(step);
    const senses = observe(arena, 1);
    assertClose(senses, step.Senses, 1e-4);
    assertClose(pack.scores(senses), step.Scores, 1e-2);
    assert.deepEqual(pack.decide(arena), step.Actions.slice(1));
    const [runner, ...hunters] = step.Actions.map((action) => DIRECTIONS[action]);
    for (let i = 0; i < RULES.ticksPerDecision; i += 1) arena.tick(runner, hunters);
    assert.equal(arena.collected, step.Collected);
    if (step.Outcome !== "TimeUp") assert.equal(arena.outcome, step.Outcome);
    [arena.runner, ...arena.hunters].forEach((body, i) =>
      assertClose([...body.position, ...body.velocity], step.BodiesAfter[i], 2e-3));
  }
  assert.ok(steps.some((step) => step.Outcome === "Caught"));
});

test("new arenas start fair and a standing player is caught by every trained stage", () => {
  for (let seed = 0; seed < 20; seed += 1) {
    const arena = new HuntArena(seed);
    assert.equal(arena.pillars.length, RULES.pillars);
    assert.ok(arena.hunters.every(({ position }) =>
      distance(position, arena.runner.position) >= RULES.spawnDistance));
  }
  for (const pack of [new DirectPack(), loadPack(3), loadPack(4)]) {
    const arena = new HuntArena(3);
    while (arena.outcome === "Running") {
      const wishes = pack.decide(arena).map((action) => DIRECTIONS[action]);
      for (let i = 0; i < RULES.ticksPerDecision; i += 1) arena.tick([0, 0], wishes);
    }
    assert.equal(arena.outcome, "Caught");
  }
});

test("the dash is short and has to recharge", () => {
  const arena = new HuntArena(1);
  const still = arena.hunters.map(() => [0, 0]);
  arena.tick([1, 0], still, true);
  assert.ok(arena.dashing && arena.dashCharge < 0.1);
  for (let i = 0; i < 20; i += 1) arena.tick([1, 0], still, true);
  assert.ok(!arena.dashing && arena.dashCharge < 1);
});
