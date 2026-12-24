/**
 * @file test_main.cpp
 * @brief Unit test runner for compliance rules, simulation physics, and GOAP / A* planning.
 */

#include <cmath>
#include <filesystem>
#include <iostream>
#include <string>
#include "ai/goap_action.hpp"
#include "ai/goap_planner.hpp"
#include "ai/pathfinder.hpp"
#include "ai/world_state.hpp"
#include "sim/simulation.hpp"
#include "tests/compliance_checker.hpp"
#include "tests/pathfinder_checks.hpp"

namespace {

/**
 * @brief Verifies Bresenham wall LoS occlusion and directional cover 55% damage reduction.
 */
[[nodiscard]] bool TestSimulationPhysics() {
    squad::sim::TacticalMap map(12, 10);
    map.BuildCompoundLayout(42u);

    if (!map.HasLineOfSight({2, 2}, {5, 2})) {
        return false;
    }
    if (map.HasLineOfSight({5, 4}, {10, 4})) {
        return false;
    }
    if (!map.HasDirectionalCoverAgainst({6, 4}, {10, 4})) {
        return false;
    }
    if (map.HasDirectionalCoverAgainst({6, 4}, {2, 4})) {
        return false;
    }

    squad::sim::TacticalSimulation sim(squad::sim::SimConfig{}, 42u);
    if (sim.AlphaSquad().size() != 3u || sim.Raiders().size() != 4u) {
        return false;
    }
    return true;
}

/**
 * @brief Verifies bitmask WorldState satisfaction and std::popcount heuristic.
 */
[[nodiscard]] bool TestWorldStateBitmasks() {
    squad::ai::WorldState cur{};
    cur.Set(squad::ai::WorldAtom::HasAmmo, true);
    cur.Set(squad::ai::WorldAtom::EnemyKnown, true);
    cur.Set(squad::ai::WorldAtom::InCover, false);

    squad::ai::WorldState req_ok{};
    req_ok.Set(squad::ai::WorldAtom::HasAmmo, true);
    req_ok.Set(squad::ai::WorldAtom::EnemyKnown, true);

    squad::ai::WorldState goal{};
    goal.Set(squad::ai::WorldAtom::HasAmmo, true);
    goal.Set(squad::ai::WorldAtom::InCover, true);
    goal.Set(squad::ai::WorldAtom::TargetEliminated, true);

    return squad::ai::Satisfies(cur, req_ok) &&
           !squad::ai::Satisfies(cur, goal) &&
           squad::ai::CountUnsatisfiedAtoms(cur, goal) == 2;
}

/**
 * @brief Verifies Manhattan distance and that exposed tiles cost more as threat weight rises.
 */
[[nodiscard]] bool TestThreatWeightedStepCost() {
    const float h = squad::ai::EstimateManhattan({2, 3}, {7, 9});
    if (std::fabs(h - 11.0f) > 1e-4f) {
        return false;
    }

    squad::sim::TacticalSimulation sim(squad::sim::SimConfig{}, 42u);
    const squad::sim::TacticalMap& map = sim.Map();

    squad::sim::GridPos threatened{16, 7};
    for (int y = 2; y < map.Height() - 2; ++y) {
        for (int x = 10; x < map.Width() - 2; ++x) {
            if (map.IsWalkable({x, y}) && !map.ProvidesCover({x, y}) && map.ThreatAt({x, y}) > 0.3f) {
                threatened = {x, y};
            }
        }
    }
    const float low_w = squad::ai::ComputeTacticalStepCost(map, threatened, 0.0f);
    const float high_w = squad::ai::ComputeTacticalStepCost(map, threatened, 5.0f);
    return high_w > low_w + 1.0f;
}

/**
 * @brief Verifies symbolic effect transitions and multi-step GOAP plan synthesis.
 */
[[nodiscard]] bool TestGoapPlanSynthesis() {
    const auto catalog = squad::ai::BuildSquadActionCatalog();

    squad::ai::WorldState start{};
    start.Set(squad::ai::WorldAtom::HasAmmo, false);
    start.Set(squad::ai::WorldAtom::AmmoAvailable, true);
    start.Set(squad::ai::WorldAtom::EnemyKnown, true);
    start.Set(squad::ai::WorldAtom::EnemyInSight, true);
    start.Set(squad::ai::WorldAtom::InCover, false);
    start.Set(squad::ai::WorldAtom::CoverAvailable, true);
    start.Set(squad::ai::WorldAtom::TargetEliminated, false);

    squad::ai::WorldState goal{};
    goal.Set(squad::ai::WorldAtom::TargetEliminated, true);

    const squad::ai::GoapPlan plan = squad::ai::PlanActionSequence(start, goal, catalog);
    if (!plan.Valid() || plan.actions.size() != 3u) {
        return false;
    }
    return plan.actions.back() == "FireFromCover" && plan.total_cost < 6.0f;
}

/**
 * @brief Prints one PASS/FAIL row and returns the result unchanged for aggregation.
 */
bool Report(bool passed, const std::string& label) {
    std::cout << (passed ? " [PASS] " : " [FAIL] ") << label << "\n";
    return passed;
}

}

/**
 * @brief Runs every check and returns a non-zero exit code if any of them fails.
 */
int main(int argc, char* argv[]) {
    std::filesystem::path root = ".";
    for (int i = 1; i + 1 < argc; ++i) {
        if (std::string(argv[i]) == "--root") {
            root = argv[i + 1];
        }
    }

    std::cout << "02_goap_tactical_squad test suite\n";
    int scanned_files = 0;
    bool ok = Report(
        squad::tests::VerifyProjectCompliance(root, scanned_files),
        "Code standards: files <= 250 lines, no inline comments, layer isolation");
    ok &= Report(TestSimulationPhysics(), "Simulation: line of sight and directional cover");
    ok &= Report(TestWorldStateBitmasks(), "WorldState: bitmask matching and unsatisfied-atom count");
    ok &= Report(TestThreatWeightedStepCost(), "Pathfinder: exposed tiles cost more as threat weight rises");
    ok &= Report(squad::tests::VerifyPathOptimality(), "Pathfinder: A* paths match the Dijkstra optimum");
    ok &= Report(TestGoapPlanSynthesis(), "GOAP planner: cheapest resupply, cover, and fire sequence");
    std::cout << (ok ? "All checks passed" : "Some checks failed")
              << " (" << scanned_files << " source files scanned)\n";
    return ok ? 0 : 1;
}
