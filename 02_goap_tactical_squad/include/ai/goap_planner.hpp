/**
 * @file goap_planner.hpp
 * @brief Forward A* symbolic action-sequence synthesizer for GOAP agents.
 */

#ifndef AIGAMESTUDIO_AI_GOAP_PLANNER_HPP
#define AIGAMESTUDIO_AI_GOAP_PLANNER_HPP

#include <string>
#include <vector>
#include "ai/goap_action.hpp"
#include "ai/world_state.hpp"

namespace squad::ai {

/**
 * @brief Synthesized multi-step action plan and total estimated plan cost.
 */
struct GoapPlan {
    std::vector<std::string> actions{};
    float total_cost{0.0f};

    /**
     * @brief Indicates whether a valid non-empty action chain was discovered.
     *
     * @return True if at least one action exists in the plan.
     */
    [[nodiscard]] bool Valid() const noexcept { return !actions.empty(); }
};

/**
 * @brief Applies an action's symbolic effects onto a copy of current state.
 *
 * Atoms outside `effects.care_mask` keep their current value.
 *
 * @param current Symbolic state prior to executing the action.
 * @param effects Symbolic effect specification of the chosen action.
 * @return Successor WorldState after applying effects.
 */
[[nodiscard]] WorldState ApplyActionEffects(
    WorldState current,
    const WorldState& effects) noexcept;

/**
 * @brief Searches the symbolic action graph via A* to satisfy goal from initial_state.
 *
 * @param initial_state Observed current world facts for the planning agent.
 * @param goal Desired symbolic world state.
 * @param catalog Available GOAP actions.
 * @return Optimal lowest-cost GoapPlan, or empty GoapPlan if unreachable.
 */
[[nodiscard]] GoapPlan PlanActionSequence(
    const WorldState& initial_state,
    const WorldState& goal,
    const std::vector<GoapAction>& catalog);

}

#endif
