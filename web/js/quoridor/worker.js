/**
 * @file Runs the search in the background so the page never freezes.
 */

import { loadJson, loadWeights } from "../shared/load.js";
import { Network } from "./network.js";
import { lookahead, search } from "./search.js";

const networks = new Map();

/** Loads the network of a stage once and remembers it. */
async function getNetwork(stage) {
  if (!networks.has(stage)) {
    const root = new URL("../../models/", import.meta.url);
    const stages = await loadJson(new URL("quoridor.json", root));
    const weights = await loadWeights(new URL(`quoridor_stage${stage}.bin`, root));
    networks.set(stage, new Network(weights, stages[stage - 1]));
  }
  return networks.get(stage);
}

self.addEventListener("message", async ({ data }) => {
  const { id, state, player, simulations } = data;
  try {
    const answer = player === "bot"
      ? { action: lookahead(state, 3) }
      : search(await getNetwork(Number(player)), state, simulations);
    self.postMessage({ id, ...answer });
  } catch (error) {
    self.postMessage({ id, error: error.message });
  }
});
