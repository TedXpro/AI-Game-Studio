/**
 * @file Checks that the charts show exactly what the training logs of the projects say.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const read = (path) => JSON.parse(readFileSync(new URL(`../../${path}`, import.meta.url), "utf8"));
const charts = read("web/data/training.json");
const heights = (name) => charts[name].points.map(([, y]) => y);

test("the drone's curve matches its training log", () => {
  const log = read("01_rl_raycast_arena/checkpoints/training_history.json");
  assert.deepEqual(heights("drone-gold"), log.eval_cores);
  assert.deepEqual(charts["drone-gold"].points.map(([x]) => x), log.eval_episodes);
});

test("the board game's curves match its training log", () => {
  const log = read("03_alphazero_quoridor/checkpoints/training_history.json");
  assert.deepEqual(heights("quoridor-strength"), log.reference_score);
  assert.deepEqual(heights("quoridor-first"), log.first_player_wins);
});

test("the hunters' curves match their training log", () => {
  const log = read("04_unity_pack_hunters/training/training_history.json");
  assert.deepEqual(heights("hunters-catches"), log.map((row) => Number(row.CatchRate.toFixed(4))));
  assert.equal(charts["hunters-catches"].points.at(-1)[0], log.at(-1).Iteration);
});
