/**
 * @file The squad's action planner. Mirrors src/ai/goap_planner.cpp and the C++ action list.
 */

export const FACTS = [
  "hasAmmo", "ammoNearby", "wounded", "medkitNearby", "mateWounded", "nextToMate",
  "hasMedicine", "knowsRaider", "raiderInSight", "inCover", "coverNearby", "raiderDown", "scouted",
];

export const ACTIONS = [
  { name: "ResupplyAmmo", needs: { ammoNearby: true }, gives: { hasAmmo: true }, cost: 2.5 },
  { name: "UseMedkit", needs: { wounded: true, medkitNearby: true }, gives: { wounded: false }, cost: 2 },
  { name: "RouteToAlly", needs: { mateWounded: true, hasMedicine: true }, gives: { nextToMate: true }, cost: 2 },
  { name: "HealTeammate", needs: { mateWounded: true, nextToMate: true, hasMedicine: true }, gives: { mateWounded: false }, cost: 1 },
  { name: "FlankEnemy", needs: { knowsRaider: true, hasAmmo: true }, gives: { raiderInSight: true }, cost: 2.2 },
  { name: "TakeCover", needs: { knowsRaider: true, coverNearby: true }, gives: { inCover: true }, cost: 1.4 },
  { name: "FireFromCover", needs: { raiderInSight: true, hasAmmo: true, inCover: true }, gives: { raiderDown: true }, cost: 1.5 },
  { name: "ExposedFire", needs: { raiderInSight: true, hasAmmo: true }, gives: { raiderDown: true }, cost: 9.5 },
  { name: "ReconSweep", needs: {}, gives: { scouted: true }, cost: 2 },
];

/** Packs named facts into bits and remembers which facts were named. */
function pack(facts) {
  let values = 0;
  let mask = 0;
  for (const [name, value] of Object.entries(facts)) {
    const bit = 1 << FACTS.indexOf(name);
    mask |= bit;
    if (value) values |= bit;
  }
  return { values, mask };
}

const CATALOG = ACTIONS.map(({ needs, gives, cost }) => ({ needs: pack(needs), gives: pack(gives), cost: Math.fround(cost) }));

/** Tells whether a state contains everything that is required. */
const satisfies = (state, { values, mask }) => (state & mask) === (values & mask);

/** Counts how many required facts are still wrong. */
function distanceTo(state, { values, mask }) {
  let open = (state ^ values) & mask;
  let count = 0;
  for (; open; open &= open - 1) count += 1;
  return count;
}

/** Binary heap with the same order of equal entries as std::priority_queue. */
class Heap {
  constructor() {
    this.items = [];
  }

  /** Moves an entry up from a free position. */
  rise(hole, item) {
    let at = hole;
    while (at > 0) {
      const parent = (at - 1) >> 1;
      if (!(this.items[parent].total > item.total)) break;
      this.items[at] = this.items[parent];
      at = parent;
    }
    this.items[at] = item;
  }

  /** Adds an entry. */
  push(item) {
    this.items.push(item);
    this.rise(this.items.length - 1, item);
  }

  /** Removes the entry with the lowest total. */
  pop() {
    const top = this.items[0];
    const moved = this.items.pop();
    const count = this.items.length;
    if (count === 0) return top;
    let hole = 0;
    while (2 * hole + 2 < count) {
      let child = 2 * hole + 2;
      if (this.items[child].total > this.items[child - 1].total) child -= 1;
      this.items[hole] = this.items[child];
      hole = child;
    }
    if (2 * hole + 1 < count) {
      this.items[hole] = this.items[2 * hole + 1];
      hole = 2 * hole + 1;
    }
    this.rise(hole, moved);
    return top;
  }
}

/** Follows the parents back to the start and lists the actions in order. */
function readPlan(nodes, last) {
  const plan = [];
  for (let node = nodes[last]; node.action >= 0; node = nodes[node.parent]) {
    plan.unshift(ACTIONS[node.action]);
  }
  return plan;
}

/**
 * Finds the cheapest sequence of actions that reaches a goal.
 * @param {object} facts Current truth of every fact.
 * @param {object} goal Facts that should become true or false.
 * @returns {object[]} Actions in order; empty when the goal is reached or out of reach.
 */
export function findPlan(facts, goal) {
  const start = pack(facts).values;
  const wanted = pack(goal);
  if (satisfies(start, wanted)) return [];
  const nodes = [{ state: start, parent: -1, action: -1, cost: 0 }];
  const cheapest = new Map([[start, 0]]);
  const open = new Heap();
  open.push({ node: 0, total: distanceTo(start, wanted) });
  while (open.items.length > 0 && nodes.length < 256) {
    const { node } = open.pop();
    const current = nodes[node];
    if (satisfies(current.state, wanted)) return readPlan(nodes, node);
    CATALOG.forEach(({ needs, gives, cost }, action) => {
      if (!satisfies(current.state, needs)) return;
      const state = (current.state & ~gives.mask) | (gives.values & gives.mask);
      const spent = Math.fround(current.cost + cost);
      if (state === current.state || cheapest.get(state) <= spent) return;
      cheapest.set(state, spent);
      nodes.push({ state, parent: node, action, cost: spent });
      open.push({ node: nodes.length - 1, total: Math.fround(spent + distanceTo(state, wanted)) });
    });
  }
  return [];
}

/** Picks the most urgent goal, as the squad controller does before it plans. */
export function chooseGoal(facts) {
  if (facts.wounded && facts.medkitNearby) return { name: "SurviveMedkit", wants: { wounded: false } };
  if (facts.mateWounded && facts.hasMedicine) return { name: "TriageSquad", wants: { mateWounded: false } };
  if (!facts.hasAmmo && facts.ammoNearby) return { name: "ReloadSupply", wants: { hasAmmo: true } };
  if (facts.knowsRaider && facts.hasAmmo) return { name: "EliminateThreat", wants: { raiderDown: true } };
  return { name: "SweepCompound", wants: { scouted: true } };
}
