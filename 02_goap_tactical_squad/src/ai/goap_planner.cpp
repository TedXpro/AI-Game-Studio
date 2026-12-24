/**
 * @file goap_planner.cpp
 * @brief Implementation of symbolic state transitions and A* GOAP action search.
 */

#include "ai/goap_planner.hpp"
#include <algorithm>
#include <queue>
#include <unordered_map>

namespace squad::ai {

namespace {

/**
 * @brief Search tree record storing symbolic state, parent index, and accumulated costs.
 */
struct PlanNode {
    WorldState state{};
    int parent_index{-1};
    int action_index{-1};
    float g_cost{0.0f};
    float f_cost{0.0f};
};

/**
 * @brief Min-heap entry referencing a PlanNode index in the search arena.
 */
struct HeapEntry {
    int node_index{0};
    float f_cost{0.0f};

    [[nodiscard]] bool operator>(const HeapEntry& other) const noexcept {
        return f_cost > other.f_cost;
    }
};

/**
 * @brief Reconstructs ordered action names by walking parent links back to the root.
 */
GoapPlan ExtractPlan(
    int goal_node_idx,
    const std::vector<PlanNode>& arena,
    const std::vector<GoapAction>& catalog) {
    GoapPlan result;
    result.total_cost = arena[static_cast<size_t>(goal_node_idx)].g_cost;
    int cursor = goal_node_idx;
    while (cursor >= 0 && arena[static_cast<size_t>(cursor)].action_index >= 0) {
        const int act_idx = arena[static_cast<size_t>(cursor)].action_index;
        result.actions.push_back(catalog[static_cast<size_t>(act_idx)].name);
        cursor = arena[static_cast<size_t>(cursor)].parent_index;
    }
    std::reverse(result.actions.begin(), result.actions.end());
    return result;
}

}

WorldState ApplyActionEffects(WorldState current, const WorldState &effects) noexcept {
    current.values &= ~effects.care_mask;
    current.values |= (effects.values & effects.care_mask);
    current.care_mask |= effects.care_mask;
    return current;
}

/**
 * @brief Expands one action into a successor node when it applies and improves on known costs.
 *
 * @param current_node Node being expanded.
 * @param current_idx Arena index of the node being expanded.
 * @param action Candidate GOAP action.
 * @param action_idx Catalog index of the candidate action.
 * @param goal Desired symbolic goal state, used for the A* heuristic.
 * @param best_g Cheapest known cost per symbolic state, updated on success.
 * @param out_successor Receives the new node on success.
 * @return False if preconditions fail, nothing changes, or the state was reached more cheaply.
 */
[[nodiscard]] bool TryBuildSuccessorNode(
    const PlanNode &current_node,
    int current_idx,
    const GoapAction &action,
    int action_idx,
    const WorldState &goal,
    std::unordered_map<uint32_t, float> &best_g,
    PlanNode &out_successor) {
    if (!Satisfies(current_node.state, action.preconditions))
    {
        return false;
    }
    const WorldState next_state = ApplyActionEffects(current_node.state, action.effects);
    if (next_state.values == current_node.state.values)
    {
        return false;
    }
    const float new_g = current_node.g_cost + action.cost;
    const auto it = best_g.find(next_state.values);
    if (it != best_g.end() && it->second <= new_g)
    {
        return false;
    }
    best_g[next_state.values] = new_g;
    const float h = static_cast<float>(CountUnsatisfiedAtoms(next_state, goal));
    out_successor = PlanNode{next_state, current_idx, action_idx, new_g, new_g + h};
    return true;
}

GoapPlan PlanActionSequence(
    const WorldState& initial_state,
    const WorldState& goal,
    const std::vector<GoapAction>& catalog) {
    if (Satisfies(initial_state, goal)) {
        return GoapPlan{};
    }

    std::vector<PlanNode> arena;
    arena.reserve(128);
    const float h0 = static_cast<float>(CountUnsatisfiedAtoms(initial_state, goal));
    arena.push_back(PlanNode{initial_state, -1, -1, 0.0f, h0});

    std::priority_queue<HeapEntry, std::vector<HeapEntry>, std::greater<HeapEntry>> open;
    open.push(HeapEntry{0, h0});

    std::unordered_map<uint32_t, float> best_g;
    best_g[initial_state.values] = 0.0f;

    while (!open.empty() && arena.size() < 256) {
        const HeapEntry top = open.top();
        open.pop();

        const PlanNode current = arena[static_cast<size_t>(top.node_index)];
        if (Satisfies(current.state, goal)) {
            return ExtractPlan(top.node_index, arena, catalog);
        }

        for (size_t i = 0; i < catalog.size(); ++i) {
            PlanNode successor{};
            if (TryBuildSuccessorNode(
                    current,
                    top.node_index,
                    catalog[i],
                    static_cast<int>(i),
                    goal,
                    best_g,
                    successor)) {
                const int new_idx = static_cast<int>(arena.size());
                arena.push_back(successor);
                open.push(HeapEntry{new_idx, successor.f_cost});
            }
        }
    }
    return GoapPlan{};
}

}
