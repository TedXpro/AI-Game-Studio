/**
 * @file Lets visitors change the facts a soldier knows and shows the plan that follows.
 */

import { chooseGoal, FACTS, findPlan } from "./planner.js";
import { toWords } from "./words.js";

const GOALS = {
  SurviveMedkit: "Survive", TriageSquad: "Help the teammate", ReloadSupply: "Get ammunition",
  EliminateThreat: "Take out the raider", SweepCompound: "Search the area",
};
const form = document.querySelector("#facts");
const steps = document.querySelector("#plan");

/** Reads the switches; facts without a switch are false. */
function readFacts() {
  return Object.fromEntries(FACTS.map((name) => [name, Boolean(form.elements[name]?.checked)]));
}

/** Creates one step of the plan with its cost. */
function describeStep({ name, cost }) {
  const item = document.createElement("li");
  const title = document.createElement("b");
  title.textContent = toWords(name);
  const price = document.createElement("span");
  price.textContent = `costs ${cost}`;
  item.append(title, price);
  return item;
}

/** Plans again and shows the result. */
function update() {
  const facts = readFacts();
  const goal = chooseGoal(facts);
  const plan = findPlan(facts, goal.wants);
  const total = plan.reduce((sum, { cost }) => sum + cost, 0);
  document.querySelector("#goal").textContent = GOALS[goal.name];
  document.querySelector("#total").textContent = `Total cost ${total.toFixed(1)}`;
  steps.replaceChildren(...plan.map(describeStep));
}

form.addEventListener("change", update);
update();
