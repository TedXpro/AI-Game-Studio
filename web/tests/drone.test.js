/**
 * @file Compares the browser drone with single steps recorded from the Python version.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { Arena, ARENA } from "../js/drone/arena.js";
import { HumanPilot, NetworkPilot, RulePilot } from "../js/drone/pilots.js";
import { Sensors } from "../js/drone/sensors.js";

const file = (path) => new URL(`../${path}`, import.meta.url);
const steps = JSON.parse(readFileSync(file("tests/drone_steps.json"), "utf8"));
const stages = JSON.parse(readFileSync(file("models/drone.json"), "utf8"));

/** Loads a network the same way the page does. */
function loadPilot(stage) {
  const bytes = readFileSync(file(`models/drone_stage${stage}.bin`));
  const weights = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);
  return new NetworkPilot(weights, stages[stage - 1].actionHold);
}

/** Checks that two nested number lists agree within a tolerance. */
function assertClose(actual, expected, tolerance, label) {
  const a = [...actual].flat();
  const b = [...expected].flat();
  assert.equal(a.length, b.length, label);
  a.forEach((value, i) =>
    assert.ok(Math.abs(value - b[i]) <= tolerance, `${label}[${i}]: ${value} vs ${b[i]}`));
}

/** Rebuilds a recorded room. */
function restore(state) {
  const arena = new Arena(0);
  Object.assign(arena, structuredClone(state));
  return arena;
}

test("every recorded step gives the same motion, senses, scores and rule decision", () => {
  const champion = loadPilot(4);
  const rules = new RulePilot();
  for (const row of steps) {
    const arena = restore(row.before);
    const sensors = new Sensors(arena);
    sensors.previousDanger = row.before.previousDanger;
    arena.step(row.action);
    assert.equal(arena.crashed, row.crashed);
    assert.equal(arena.collected, row.collected);
    assertClose(arena.position, row.after.position, 1e-3, "position");
    assertClose(arena.velocity, row.after.velocity, 1e-4, "velocity");
    assertClose(arena.hazards, row.after.hazards, 1e-3, "hazards");
    assertClose(arena.hazardVelocities, row.after.hazardVelocities, 1e-5, "hazard speed");
    arena.cores = row.after.cores;
    sensors.update();
    assertClose(sensors.observation, row.observation, 2e-3, "observation");
    assertClose(champion.qValues(Float32Array.from(row.observation)), row.qValues, 1e-3, "scores");
    assert.equal(rules.choose(Float32Array.from(row.observation)), row.ruleAction);
  }
  assert.ok(steps.some((row) => row.crashed) && steps.some((row) => row.collected));
});

test("the same seed always builds the same room", () => {
  const [a, b, c] = [new Arena(7), new Arena(7), new Arena(8)];
  assert.deepEqual([a.hazards, a.cores, a.heading], [b.hazards, b.cores, b.heading]);
  assert.notDeepEqual(a.hazards, c.hazards);
});

test("browser flights are as good as the Python benchmark", () => {
  const average = (pilot, rooms) => {
    let cores = 0;
    for (let seed = 0; seed < rooms; seed += 1) {
      const arena = new Arena(5000 + seed);
      const sensors = new Sensors(arena);
      pilot.reset();
      while (!arena.finished) {
        arena.step(pilot.choose(sensors.observation));
        sensors.update();
      }
      cores += arena.collected;
    }
    return cores / rooms;
  };
  const champion = average(loadPilot(4), 60);
  const rules = average(new RulePilot(), 60);
  assert.ok(champion > 11.5 && champion < 17.5, `champion ${champion}`);
  assert.ok(rules > 12 && rules < 16, `rules ${rules}`);
  assert.ok(average(loadPilot(1), 20) < 1);
});

test("held keys become the matching action", () => {
  const pilot = new HumanPilot();
  Object.assign(pilot.held, { left: true, thrust: true });
  assert.equal(pilot.choose(), 4);
  pilot.held.right = true;
  assert.equal(pilot.choose(), 1);
  assert.equal(ARENA.maxSteps, 1000);
});
