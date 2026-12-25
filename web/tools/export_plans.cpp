/**
 * @file export_plans.cpp
 * @brief Writes the plan of the C++ planner for every combination of facts as a test reference.
 *
 * Build and run from the repository root:
 * g++ -std=c++20 -O2 -I 02_goap_tactical_squad/include web/tools/export_plans.cpp
 *     02_goap_tactical_squad/src/ai/goap_planner.cpp -o export_plans
 * ./export_plans web/tests/squad_plans.json
 */

#include "ai/goap_action.hpp"
#include "ai/goap_planner.hpp"
#include <algorithm>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

namespace {

using squad::ai::WorldAtom;
using squad::ai::WorldState;

constexpr uint32_t kFreeFacts = 11;

/**
 * @brief Builds the planner's view of a situation from a bit pattern.
 *
 * @param bits One bit per fact, in the order of WorldAtom.
 * @return Symbolic state with all thirteen facts set; the last two are always false.
 */
WorldState StateFromBits(uint32_t bits) {
    WorldState state{};
    for (uint32_t atom = 0; atom < kFreeFacts + 2; ++atom) {
        state.Set(static_cast<WorldAtom>(atom), atom < kFreeFacts && ((bits >> atom) & 1u) != 0u);
    }
    return state;
}

/**
 * @brief Picks the goal in the same order as SquadController::StepGoapAgent.
 *
 * @param state Current situation of one soldier.
 * @return Goal state for the planner.
 */
WorldState ChooseGoal(const WorldState& state) {
    WorldState goal{};
    if (state.Get(WorldAtom::SelfWounded) && state.Get(WorldAtom::MedkitAvailable)) {
        goal.Set(WorldAtom::SelfWounded, false);
    } else if (state.Get(WorldAtom::AllyWounded) && state.Get(WorldAtom::HasMedCharge)) {
        goal.Set(WorldAtom::AllyWounded, false);
    } else if (!state.Get(WorldAtom::HasAmmo) && state.Get(WorldAtom::AmmoAvailable)) {
        goal.Set(WorldAtom::HasAmmo, true);
    } else if (state.Get(WorldAtom::EnemyKnown) &&
               (state.Get(WorldAtom::HasAmmo) || state.Get(WorldAtom::AmmoAvailable))) {
        goal.Set(WorldAtom::TargetEliminated, true);
    } else {
        goal.Set(WorldAtom::SectorScouted, true);
    }
    return goal;
}

/**
 * @brief Joins the action names of a plan.
 *
 * @param plan Result of the planner.
 * @return Names separated by spaces.
 */
std::string JoinActions(const squad::ai::GoapPlan& plan) {
    std::string text;
    for (const std::string& name : plan.actions) {
        text += text.empty() ? name : " " + name;
    }
    return text;
}

}

/**
 * @brief Plans for all combinations and writes the distinct plans plus one index per combination.
 *
 * @param argc Number of arguments.
 * @param argv Program name and target file.
 * @return Zero on success.
 */
int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "Usage: export_plans <target.json>\n";
        return 1;
    }
    const auto catalog = squad::ai::BuildSquadActionCatalog();
    std::vector<std::string> plans;
    std::string indices;
    for (uint32_t bits = 0; bits < (1u << kFreeFacts); ++bits) {
        const WorldState state = StateFromBits(bits);
        const std::string plan = JoinActions(squad::ai::PlanActionSequence(state, ChooseGoal(state), catalog));
        const auto found = std::find(plans.begin(), plans.end(), plan);
        indices += (bits == 0 ? "" : ",") + std::to_string(found - plans.begin());
        if (found == plans.end()) {
            plans.push_back(plan);
        }
    }
    std::ofstream file(argv[1], std::ios::binary);
    file << "{\"plans\":[";
    for (size_t i = 0; i < plans.size(); ++i) {
        file << (i == 0 ? "\"" : ",\"") << plans[i] << "\"";
    }
    file << "],\"cases\":[" << indices << "]}\n";
    std::cout << plans.size() << " different plans for " << (1u << kFreeFacts) << " situations\n";
    return 0;
}
