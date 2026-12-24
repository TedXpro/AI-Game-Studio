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
 * Formula: base cost `1.0f` plus `threat_weight * map.ThreatAt(next_tile)`, minus a
 * `0.25f` cover bonus when `map.ProvidesCover(next_tile)` is true, clamped >= `0.5f`.
 *
 * @param map Tactical map containing walls, cover geometry, and enemy threat field.
 * @param next_tile Candidate neighbor cell being entered.
 * @param threat_weight Multiplier controlling how strongly the agent avoids enemy sightlines.
 * @return Positive traversal cost (>= 0.5f).
 */
[[nodiscard]] float ComputeTacticalStepCost(
    const sim::TacticalMap& map,
    sim::GridPos next_tile,
    float threat_weight) noexcept;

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
