/**
 * @file raider_ai.hpp
 * @brief Deterministic patrol and opportunistic engagement logic for hostile Raider grunts.
 */

#ifndef AIGAMESTUDIO_SIM_RAIDER_AI_HPP
#define AIGAMESTUDIO_SIM_RAIDER_AI_HPP

#include <cstdint>
#include <vector>
#include "sim/simulation.hpp"
#include "sim/world_types.hpp"

namespace squad::sim {

/**
 * @brief Generates one simulation tick of patrol or direct-fire commands for all Raiders.
 *
 * @param sim Read-only tactical simulation snapshot.
 * @param rng_state Mutable linear-congruential PRNG state for deterministic patrols.
 * @return Vector of commands aligned with `sim.Raiders()`.
 */
[[nodiscard]] inline std::vector<Command> ComputeRaiderTickCommands(
    const TacticalSimulation& sim,
    uint32_t& rng_state) {
    const std::vector<Soldier>& raiders = sim.Raiders();
    const std::vector<Soldier>& alpha = sim.AlphaSquad();
    std::vector<Command> cmds(raiders.size());
    constexpr GridPos kDirs[4] = {{-1, 0}, {0, 1}, {0, -1}, {1, 0}};

    for (size_t i = 0; i < raiders.size(); ++i) {
        const Soldier& r = raiders[i];
        if (!r.alive) {
            continue;
        }
        const Soldier* best_target = nullptr;
        int best_dist = 999;
        for (const Soldier& a : alpha) {
            if (!a.alive) {
                continue;
            }
            const int d = r.pos.ManhattanTo(a.pos);
            if (d <= r.vision_range && sim.Map().HasLineOfSight(r.pos, a.pos) && d < best_dist) {
                best_dist = d;
                best_target = &a;
            }
        }
        if (best_target != nullptr && best_dist <= r.attack_range && r.ammo > 0 && r.cooldown == 0) {
            cmds[i] = Command{Command::Type::Shoot, best_target->pos, best_target->id};
            continue;
        }
        if (best_target != nullptr) {
            for (const GridPos d : kDirs) {
                const GridPos next{r.pos.x + d.x, r.pos.y + d.y};
                if (sim.IsTileFree(next) && next.ManhattanTo(best_target->pos) < best_dist) {
                    cmds[i] = Command{Command::Type::MoveStep, next, -1};
                    break;
                }
            }
            continue;
        }
        rng_state = rng_state * 1664525u + 1013904223u;
        const GridPos patrol_step = kDirs[(rng_state >> 16) % 4];
        const GridPos cand{r.pos.x + patrol_step.x, r.pos.y + patrol_step.y};
        if (cand.x >= 11 && sim.IsTileFree(cand)) {
            cmds[i] = Command{Command::Type::MoveStep, cand, -1};
        }
    }
    return cmds;
}

}

#endif
