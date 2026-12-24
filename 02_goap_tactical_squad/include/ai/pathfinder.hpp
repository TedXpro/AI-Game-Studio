/**
 * @file pathfinder.hpp
 * @brief Threat-aware spatial A* navigation over the 2D tactical grid.
 */

#ifndef AIGAMESTUDIO_AI_PATHFINDER_HPP
#define AIGAMESTUDIO_AI_PATHFINDER_HPP

#include <vector>
#include "sim/tactical_map.hpp"
#include "sim/world_types.hpp"

namespace squad::ai {

/**
 * @brief Cost of entering an unthreatened tile that offers no cover.
 */
inline constexpr float kOpenTileCost = 1.0f;

/**
 * @brief Discount for entering a tile that touches cover geometry.
 */
inline constexpr float kCoverDiscount = 0.25f;

/**
 * @brief Cheapest possible step, used to scale the A* heuristic so it never overestimates.
 */
inline constexpr float kMinStepCost = kOpenTileCost - kCoverDiscount;

/**
 * @brief Computes Manhattan distance between two grid tiles.
 *
 * @param from Starting grid tile.
 * @param to Destination grid tile.
 * @return Non-negative number of orthogonal steps.
 */
[[nodiscard]] float EstimateManhattan(sim::GridPos from, sim::GridPos to) noexcept;

/**
 * @brief Computes threat-weighted traversal cost of stepping into next_tile.
 *
 * Adds `threat_weight * map.ThreatAt(next_tile)` to `kOpenTileCost` and subtracts
 * `kCoverDiscount` beside cover. The result is never below `kMinStepCost`.
 *
 * @param map Tactical map containing walls, cover geometry, and enemy threat field.
 * @param next_tile Candidate neighbor cell being entered.
 * @param threat_weight Multiplier controlling how strongly the agent avoids enemy sightlines.
 * @return Traversal cost, at least `kMinStepCost`.
 */
[[nodiscard]] float ComputeTacticalStepCost(
    const sim::TacticalMap& map,
    sim::GridPos next_tile,
    float threat_weight) noexcept;

/**
 * @brief Estimates the remaining path cost as Manhattan distance times the cheapest step.
 *
 * Scaling by `kMinStepCost` keeps the heuristic admissible and consistent, so A* returns a
 * cheapest path even when it runs along cover.
 *
 * @param from Tile being evaluated.
 * @param goal Destination tile.
 * @return Lower bound on the true remaining path cost.
 */
[[nodiscard]] float EstimateRemainingCost(sim::GridPos from, sim::GridPos goal) noexcept;

/**
 * @brief Computes a walkable path from start to goal minimizing distance + threat cost.
 *
 * @param map Tactical compound grid.
 * @param start Origin tile (excluded from returned step list).
 * @param goal Target tile (allowed to be occupied; path routes up to goal).
 * @param blocked Tiles currently occupied by other living units.
 * @param threat_weight Weight penalized per unit of enemy sight exposure.
 * @return Sequence of tiles starting with the immediate next step toward goal.
 */
[[nodiscard]] std::vector<sim::GridPos> FindTacticalPath(
    const sim::TacticalMap& map,
    sim::GridPos start,
    sim::GridPos goal,
    const std::vector<sim::GridPos>& blocked,
    float threat_weight);

}

#endif
