/**
 * @file pathfinder.cpp
 * @brief Implementation of spatial A* search and tactical step-cost evaluation.
 */

#include "ai/pathfinder.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

namespace squad::ai {

namespace {

/**
 * @brief Priority-queue frontier entry ordered by lowest f = g + h score.
 */
struct FrontierNode {
    sim::GridPos pos{};
    float f_score{0.0f};

    [[nodiscard]] bool operator>(const FrontierNode& other) const noexcept {
        return f_score > other.f_score;
    }
};

/**
 * @brief Reconstructs forward tile sequence from came_from parent indices.
 */
std::vector<sim::GridPos> ReconstructPath(
    int width,
    sim::GridPos start,
    sim::GridPos end,
    const std::vector<int>& came_from) {
    std::vector<sim::GridPos> path;
    sim::GridPos cur = end;
    while (cur != start) {
        path.push_back(cur);
        const int parent = came_from[static_cast<size_t>(cur.y * width + cur.x)];
        if (parent < 0) {
            return {};
        }
        cur = sim::GridPos{parent % width, parent / width};
    }
    std::reverse(path.begin(), path.end());
    return path;
}

}

float EstimateManhattan(sim::GridPos from, sim::GridPos to) noexcept {
    return static_cast<float>(from.ManhattanTo(to));
}

float EstimateRemainingCost(sim::GridPos from, sim::GridPos goal) noexcept {
    return kMinStepCost * EstimateManhattan(from, goal);
}

float ComputeTacticalStepCost(
    const sim::TacticalMap &map,
    sim::GridPos next_tile,
    float threat_weight) noexcept {
    const float threat_penalty = threat_weight * map.ThreatAt(next_tile);
    const float cover_discount = map.ProvidesCover(next_tile) ? kCoverDiscount : 0.0f;
    return std::max(kMinStepCost, kOpenTileCost + threat_penalty - cover_discount);
}

std::vector<sim::GridPos> FindTacticalPath(
    const sim::TacticalMap& map,
    sim::GridPos start,
    sim::GridPos goal,
    const std::vector<sim::GridPos>& blocked,
    float threat_weight) {
    if (start == goal || !map.InBounds(start) || !map.InBounds(goal)) {
        return {};
    }

    const int w = map.Width();
    const int total = w * map.Height();
    std::vector<float> g_score(static_cast<size_t>(total), std::numeric_limits<float>::infinity());
    std::vector<int> came_from(static_cast<size_t>(total), -1);
    std::vector<uint8_t> closed(static_cast<size_t>(total), 0u);
    std::vector<uint8_t> occupied(static_cast<size_t>(total), 0u);

    for (const sim::GridPos b : blocked) {
        if (map.InBounds(b) && b != start && b != goal) {
            occupied[static_cast<size_t>(b.y * w + b.x)] = 1u;
        }
    }

    std::priority_queue<FrontierNode, std::vector<FrontierNode>, std::greater<FrontierNode>> open;
    const int start_idx = start.y * w + start.x;
    g_score[static_cast<size_t>(start_idx)] = 0.0f;
    open.push(FrontierNode{start, EstimateRemainingCost(start, goal)});

    constexpr sim::GridPos kDirs[4] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};

    while (!open.empty()) {
        const sim::GridPos current = open.top().pos;
        open.pop();

        if (current == goal) {
            return ReconstructPath(w, start, goal, came_from);
        }

        const int cur_idx = current.y * w + current.x;
        if (closed[static_cast<size_t>(cur_idx)] != 0u) {
            continue;
        }
        closed[static_cast<size_t>(cur_idx)] = 1u;

        for (const sim::GridPos d : kDirs) {
            const sim::GridPos next{current.x + d.x, current.y + d.y};
            if (!map.IsWalkable(next)) {
                continue;
            }
            const int next_idx = next.y * w + next.x;
            if (occupied[static_cast<size_t>(next_idx)] != 0u || closed[static_cast<size_t>(next_idx)] != 0u) {
                continue;
            }
            const float step_cost = ComputeTacticalStepCost(map, next, threat_weight);
            const float tentative_g = g_score[static_cast<size_t>(cur_idx)] + step_cost;
            if (tentative_g < g_score[static_cast<size_t>(next_idx)]) {
                came_from[static_cast<size_t>(next_idx)] = cur_idx;
                g_score[static_cast<size_t>(next_idx)] = tentative_g;
                const float f = tentative_g + EstimateRemainingCost(next, goal);
                open.push(FrontierNode{next, f});
            }
        }
    }
    return {};
}

}
