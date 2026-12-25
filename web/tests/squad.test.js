/**
 * @file Compares the browser's action planner with plans written by the C++ engine.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";
import { chooseGoal, FACTS, findPlan } from "../js/squad/planner.js";

const reference = JSON.parse(readFileSync(new URL("squad_plans.json", import.meta.url), "utf8"));

test("the planner agrees with the C++ engine in every situation", () => {
  assert.equal(reference.cases.length, 2048);
  reference.cases.forEach((index, bits) => {
    const facts = Object.fromEntries(FACTS.map((name, i) => [name, ((bits >> i) & 1) === 1]));
    const plan = findPlan(facts, chooseGoal(facts).wants).map(({ name }) => name).join(" ");
    assert.equal(plan, reference.plans[index], `situation ${bits}`);
  });
});
