/**
 * @file Compares the browser Quoridor with positions recorded from the Python version.
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

import { encode, Network } from "../js/quoridor/network.js";
import { applyAction, initialState, legalActions, NO_WINNER } from "../js/quoridor/rules.js";
import { lookahead, search } from "../js/quoridor/search.js";

const file = (path) => new URL(`../${path}`, import.meta.url);
const rows = JSON.parse(readFileSync(file("tests/quoridor_positions.json"), "utf8"));
const stages = JSON.parse(readFileSync(file("models/quoridor.json"), "utf8"));

/** Loads a network the same way the page does. */
function loadNetwork(stage) {
  const bytes = readFileSync(file(`models/quoridor_stage${stage}.bin`));
  return new Network(new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4), stages[stage - 1]);
}

test("legal actions and results match the Python rules in every position", () => {
  assert.ok(rows.length > 200);
  for (const row of rows) {
    assert.deepEqual(legalActions(row.state), row.legal);
    assert.deepEqual(applyAction(row.state, row.action), row.next);
  }
});

test("the network gives the same scores and the search the same moves", () => {
  const network = loadNetwork(4);
  const searched = rows.filter((row) => "best" in row);
  let same = 0;
  for (const row of searched) {
    const { logits, value } = network.evaluate(encode(row.state));
    row.logits.forEach((logit, i) => assert.ok(Math.abs(logit - logits[i]) < 1e-3));
    assert.ok(Math.abs(value - row.value) < 1e-3);
    same += search(network, row.state, 40).action === row.best ? 1 : 0;
  }
  assert.ok(searched.length > 25);
  assert.ok(same / searched.length >= 0.97, `${same} of ${searched.length} moves agree`);
});

test("the champion beats the untrained network and the bot plays legal moves", () => {
  const [novice, champion] = [loadNetwork(1), loadNetwork(4)];
  for (const seat of [0, 1]) {
    let state = initialState();
    while (state.winner === NO_WINNER) {
      const network = state.toMove === seat ? champion : novice;
      state = applyAction(state, search(network, state, 20).action);
    }
    assert.equal(state.winner, seat);
  }
  const state = initialState();
  assert.ok(legalActions(state).includes(lookahead(state, 2)));
});
