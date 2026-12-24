/**
 * @file blackboard.hpp
 * @brief Shared tactical squad memory for target focus-fire and cover tile deconfliction.
 */

#ifndef AIGAMESTUDIO_AI_BLACKBOARD_HPP
#define AIGAMESTUDIO_AI_BLACKBOARD_HPP

#include <algorithm>
#include <vector>
#include "sim/simulation.hpp"
#include "sim/world_types.hpp"

namespace squad::ai {

/**
 * @brief Shared squad-level tactical intelligence updated at the start of every AI tick.
 */
class SquadBlackboard {
public:
    /**
     * @brief Clears transient tile and triage reservations at the start of a simulation tick.
     */
    void ResetTick() noexcept {
        reserved_tiles_.clear();
        focus_target_id_ = -1;
        triage_ally_id_ = -1;
    }

    /**
     * @brief Aggregates enemy sightings across living Alpha Squad members and selects focus target.
     *
     * @param sim Read-only snapshot of the tactical simulation.
     * @param share_intel True to share spotted raiders across all squadmates (Stage 4).
     */
    void UpdateIntel(const sim::TacticalSimulation& sim, bool share_intel) {
        known_enemies_.clear();
        if (!share_intel) {
            return;
        }

        for (const sim::Soldier& raider : sim.Raiders()) {
            if (!raider.alive) {
                continue;
            }
            if (IsSpottedByAnyAlpha(sim, raider)) {
                known_enemies_.push_back(raider);
            }
        }

        SelectPriorityFocusTarget(sim);
        SelectPriorityTriageAlly(sim);
    }

    /**
     * @brief Marks a tactical floor or cover tile as claimed by an Alpha Squad teammate.
     *
     * @param pos Grid tile claimed for movement or firing stance.
     */
    void ReserveTile(sim::GridPos pos) {
        if (!IsTileReserved(pos)) {
            reserved_tiles_.push_back(pos);
        }
    }

    /**
     * @brief Checks whether another squadmate already claimed the specified tile this tick.
     *
     * @param pos Candidate grid coordinate.
     * @return True if reserved on the blackboard.
     */
    [[nodiscard]] bool IsTileReserved(sim::GridPos pos) const noexcept {
        return std::find(reserved_tiles_.begin(), reserved_tiles_.end(), pos) != reserved_tiles_.end();
    }

    [[nodiscard]] const std::vector<sim::Soldier>& KnownEnemies() const noexcept { return known_enemies_; }
    [[nodiscard]] int FocusTargetId() const noexcept { return focus_target_id_; }
    [[nodiscard]] int TriageAllyId() const noexcept { return triage_ally_id_; }

private:
    std::vector<sim::Soldier> known_enemies_{};
    std::vector<sim::GridPos> reserved_tiles_{};
    int focus_target_id_{-1};
    int triage_ally_id_{-1};

    [[nodiscard]] bool IsSpottedByAnyAlpha(
        const sim::TacticalSimulation& sim,
        const sim::Soldier& raider) const noexcept {
        for (const sim::Soldier& ally : sim.AlphaSquad()) {
            if (!ally.alive) {
                continue;
            }
            const int dist = ally.pos.ManhattanTo(raider.pos);
            if (dist <= ally.vision_range && sim.Map().HasLineOfSight(ally.pos, raider.pos)) {
                return true;
            }
        }
        return false;
    }

    void SelectPriorityFocusTarget(const sim::TacticalSimulation& sim) noexcept {
        int best_score = 100000;
        for (const sim::Soldier& enemy : known_enemies_) {
            int min_dist = 999;
            for (const sim::Soldier& ally : sim.AlphaSquad()) {
                if (ally.alive) {
                    min_dist = std::min(min_dist, ally.pos.ManhattanTo(enemy.pos));
                }
            }
            const int score = enemy.hp * 2 + min_dist * 3;
            if (score < best_score) {
                best_score = score;
                focus_target_id_ = enemy.id;
            }
        }
    }

    void SelectPriorityTriageAlly(const sim::TacticalSimulation& sim) noexcept {
        int lowest_hp = 75;
        for (const sim::Soldier& ally : sim.AlphaSquad()) {
            if (ally.alive && ally.hp < lowest_hp) {
                lowest_hp = ally.hp;
                triage_ally_id_ = ally.id;
            }
        }
    }
};

}

#endif
