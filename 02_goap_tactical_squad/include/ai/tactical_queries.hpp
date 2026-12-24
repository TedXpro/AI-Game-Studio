/**
 * @file tactical_queries.hpp
 * @brief Spatial perception queries, cover firing-position search, and target selection.
 */

#ifndef AIGAMESTUDIO_AI_TACTICAL_QUERIES_HPP
#define AIGAMESTUDIO_AI_TACTICAL_QUERIES_HPP

#include <algorithm>
#include <optional>
#include <vector>
#include "ai/blackboard.hpp"
#include "sim/simulation.hpp"
#include "sim/world_types.hpp"

namespace squad::ai {

/**
 * @brief Collects coordinates of all living soldiers except the querying agent.
 *
 * @param sim Tactical simulation snapshot.
 * @param ignore_unit_id ID of the agent planning movement.
 * @return Vector of occupied grid cells.
 */
[[nodiscard]] inline std::vector<sim::GridPos> CollectOccupiedTiles(
    const sim::TacticalSimulation& sim,
    int ignore_unit_id) {
    std::vector<sim::GridPos> blocked;
    for (const sim::Soldier& a : sim.AlphaSquad()) {
        if (a.alive && a.id != ignore_unit_id) {
            blocked.push_back(a.pos);
        }
    }
    for (const sim::Soldier& r : sim.Raiders()) {
        if (r.alive && r.id != ignore_unit_id) {
            blocked.push_back(r.pos);
        }
    }
    return blocked;
}

/**
 * @brief Locates the closest active supply drop of the requested category.
 *
 * @param sim Tactical simulation snapshot.
 * @param origin Agent's current tile.
 * @param medkit True to search for medkits, false for ammo crates.
 * @return Optional grid coordinate of the nearest matching supply drop.
 */
[[nodiscard]] inline std::optional<sim::GridPos> FindNearestSupply(
    const sim::TacticalSimulation& sim,
    sim::GridPos origin,
    bool medkit) noexcept {
    std::optional<sim::GridPos> best;
    int best_dist = 9999;
    for (const sim::SupplyDrop& drop : sim.Supplies()) {
        if (!drop.active || drop.is_medkit != medkit) {
            continue;
        }
        const int dist = origin.ManhattanTo(drop.pos);
        if (dist < best_dist) {
            best_dist = dist;
            best = drop.pos;
        }
    }
    return best;
}

/**
 * @brief Selects the highest-priority hostile target visible locally or via SquadBlackboard.
 *
 * @param sim Tactical simulation snapshot.
 * @param self Querying Alpha Squad member.
 * @param blackboard Shared squad memory.
 * @param use_shared_intel True to read shared Blackboard sightings and focus target.
 * @return Pointer to chosen Raider target, or nullptr if no enemies are currently known.
 */
[[nodiscard]] inline const sim::Soldier* SelectTargetEnemy(
    const sim::TacticalSimulation& sim,
    const sim::Soldier& self,
    const SquadBlackboard& blackboard,
    bool use_shared_intel) noexcept {
    if (use_shared_intel && blackboard.FocusTargetId() >= 0) {
        const sim::Soldier* focus = sim.FindSoldier(blackboard.FocusTargetId());
        if (focus != nullptr && focus->alive) {
            return focus;
        }
    }

    const sim::Soldier* best = nullptr;
    int best_dist = 9999;
    for (const sim::Soldier& r : sim.Raiders()) {
        if (!r.alive) {
            continue;
        }
        const int d = self.pos.ManhattanTo(r.pos);
        if (d <= self.vision_range && sim.Map().HasLineOfSight(self.pos, r.pos) && d < best_dist) {
            best_dist = d;
            best = &r;
        }
    }
    return best;
}

/**
 * @brief Searches around an enemy position for an unobstructed firing tile (optionally in cover).
 *
 * @param sim Tactical simulation snapshot.
 * @param self Querying Alpha Squad soldier.
 * @param enemy_pos Grid coordinate of the hostile target.
 * @param blackboard Shared blackboard for tile deconfliction.
 * @param require_cover True to restrict candidates to directional wall cover against enemy_pos.
 * @param respect_reservations True to skip tiles already claimed by teammates.
 * @return Optional optimal firing tile coordinate.
 */
[[nodiscard]] inline std::optional<sim::GridPos> FindBestFiringTile(
    const sim::TacticalSimulation& sim,
    const sim::Soldier& self,
    sim::GridPos enemy_pos,
    const SquadBlackboard& blackboard,
    bool require_cover,
    bool respect_reservations) noexcept {
    std::optional<sim::GridPos> best_tile;
    float best_score = 1e9f;
    const int r = self.attack_range;

    for (int dy = -r; dy <= r; ++dy) {
        for (int dx = -r; dx <= r; ++dx) {
            const sim::GridPos cand{enemy_pos.x + dx, enemy_pos.y + dy};
            if (cand.ManhattanTo(enemy_pos) > r || cand == enemy_pos) {
                continue;
            }
            if (cand != self.pos && !sim.IsTileFree(cand)) {
                continue;
            }
            if (respect_reservations && cand != self.pos && blackboard.IsTileReserved(cand)) {
                continue;
            }
            if (!sim.Map().HasLineOfSight(cand, enemy_pos)) {
                continue;
            }
            const bool has_cover = sim.Map().HasDirectionalCoverAgainst(cand, enemy_pos);
            if (require_cover && !has_cover) {
                continue;
            }
            const float travel = static_cast<float>(self.pos.ManhattanTo(cand));
            const float danger = sim.Map().ThreatAt(cand) * 4.0f;
            const float cover_bonus = has_cover ? -3.0f : 0.0f;
            const float score = travel + danger + cover_bonus;
            if (score < best_score) {
                best_score = score;
                best_tile = cand;
            }
        }
    }
    return best_tile;
}

/**
 * @brief Selects a deterministic forward reconnaissance waypoint when no Raiders are spotted yet.
 *
 * @param sim Tactical simulation snapshot.
 * @param self Querying Alpha Squad member.
 * @return Walkable compound patrol waypoint.
 */
[[nodiscard]] inline sim::GridPos SelectReconWaypoint(
    const sim::TacticalSimulation& sim,
    const sim::Soldier& self) noexcept {
    const sim::GridPos waypoints[6] = {
        {16, 4}, {22, 4}, {16, 9}, {22, 9}, {16, 14}, {22, 14}};
    const int phase = (sim.TickCount() / 22 + self.id * 2) % 6;
    for (int offset = 0; offset < 6; ++offset) {
        const sim::GridPos cand = waypoints[(phase + offset) % 6];
        if (sim.Map().IsWalkable(cand)) {
            return cand;
        }
    }
    return self.pos;
}

}

#endif
