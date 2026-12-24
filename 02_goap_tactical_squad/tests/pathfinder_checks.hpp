/**
 * @file pathfinder_checks.hpp
 * @brief Optimality checks comparing threat-aware A* against a heuristic-free Dijkstra reference.
 */

#ifndef AIGAMESTUDIO_TESTS_PATHFINDER_CHECKS_HPP
#define AIGAMESTUDIO_TESTS_PATHFINDER_CHECKS_HPP

#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <limits>
#include <queue>
#include <utility>
#include <vector>
#include "ai/pathfinder.hpp"
#include "sim/simulation.hpp"

namespace squad::tests {

/**
 * @brief Computes the cheapest cost from start to every tile without using any heuristic.
 *
 * @param map Tactical compound grid.
 * @param start Origin tile.
 * @param threat_weight Multiplier applied to enemy sight exposure.
 * @return Row-major cost per tile, infinite where the tile is unreachable.
 */
[[nodiscard]] inline std::vector<float> ComputeReferenceCosts(
    const sim::TacticalMap& map,
    sim::GridPos start,
    float threat_weight) {
    using Entry = std::pair<float, int>;
    const int w = map.Width();
    std::vector<float> cost(
        static_cast<size_t>(w * map.Height()), std::numeric_limits<float>::infinity());
    std::priority_queue<Entry, std::vector<Entry>, std::greater<Entry>> open;
    cost[static_cast<size_t>(start.y * w + start.x)] = 0.0f;
    open.push({0.0f, start.y * w + start.x});
    constexpr sim::GridPos kDirs[4] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    while (!open.empty()) {
        const auto [g, idx] = open.top();
        open.pop();
        if (g > cost[static_cast<size_t>(idx)]) {
            continue;
        }
        for (const sim::GridPos d : kDirs) {
            const sim::GridPos next{idx % w + d.x, idx / w + d.y};
            if (!map.IsWalkable(next)) {
                continue;
            }
            const float next_g = g + ai::ComputeTacticalStepCost(map, next, threat_weight);
            const int next_idx = next.y * w + next.x;
            if (next_g < cost[static_cast<size_t>(next_idx)]) {
                cost[static_cast<size_t>(next_idx)] = next_g;
                open.push({next_g, next_idx});
            }
        }
    }
    return cost;
}

/**
 * @brief Sums the tactical step cost of every tile in a planned path.
 */
[[nodiscard]] inline float SumPathCost(
    const sim::TacticalMap& map,
    const std::vector<sim::GridPos>& path,
    float threat_weight) {
    float total = 0.0f;
    for (const sim::GridPos tile : path) {
        total += ai::ComputeTacticalStepCost(map, tile, threat_weight);
    }
    return total;
}

/**
 * @brief Verifies that A* returns a cheapest path for sampled tile pairs, seeds, and threat weights.
 *
 * @return True if every sampled A* path costs the same as the Dijkstra reference.
 */
[[nodiscard]] inline bool VerifyPathOptimality() {
    int pairs = 0;
    int suboptimal = 0;
    for (const uint32_t seed : {1u, 2u, 3u, 4u}) {
        const sim::TacticalSimulation sim(sim::SimConfig{}, seed);
        const sim::TacticalMap& map = sim.Map();
        const int w = map.Width();
        const int total = w * map.Height();
        for (const float threat_weight : {0.0f, 1.0f, 5.0f}) {
            for (int s = 0; s < total; s += 7) {
                const sim::GridPos start{s % w, s / w};
                if (!map.IsWalkable(start)) {
                    continue;
                }
                const std::vector<float> reference = ComputeReferenceCosts(map, start, threat_weight);
                for (int g = 0; g < total; g += 5) {
                    const sim::GridPos goal{g % w, g / w};
                    const float best = reference[static_cast<size_t>(g)];
                    if (goal == start || !std::isfinite(best)) {
                        continue;
                    }
                    const auto path = ai::FindTacticalPath(map, start, goal, {}, threat_weight);
                    ++pairs;
                    if (path.empty() || SumPathCost(map, path, threat_weight) > best + 1e-3f) {
                        ++suboptimal;
                    }
                }
            }
        }
    }
    if (suboptimal > 0) {
        std::cerr << "  [FAIL] " << suboptimal << " of " << pairs << " A* paths are not cheapest\n";
    }
    return pairs > 0 && suboptimal == 0;
}

}

#endif
