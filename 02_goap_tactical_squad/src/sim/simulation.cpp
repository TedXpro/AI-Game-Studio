/**
 * @file simulation.cpp
 * @brief Implementation of deterministic squad combat, cover mitigation, and Raider patrols.
 */

#include "sim/simulation.hpp"
#include "sim/raider_ai.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace squad::sim {

TacticalSimulation::TacticalSimulation(SimConfig config, uint32_t seed)
    : config_(config), map_(config.width, config.height) {
    Reset(seed);
}

void TacticalSimulation::Reset(uint32_t seed) {
    rng_state_ = seed * 1664525u + 1013904223u;
    tick_ = 0;
    damage_dealt_ = 0;
    healing_done_ = 0;
    tracers_.clear();
    map_.BuildCompoundLayout(seed);
    SpawnSquads(seed);
    SpawnSupplies();
    map_.UpdateThreatField(raiders_);
}

void TacticalSimulation::SpawnSquads(uint32_t seed) {
    alpha_.clear();
    raiders_.clear();

    Soldier scout{0, Team::Alpha, Role::Scout, {3, 4}, 90, 90, 4, 10, 0, 14, 8, 25, 0, true};
    Soldier vanguard{1, Team::Alpha, Role::Vanguard, {4, 9}, 135, 135, 5, 10, 0, 10, 8, 28, 0, true};
    Soldier medic{2, Team::Alpha, Role::Medic, {3, 13}, 100, 100, 4, 8, 4, 11, 7, 20, 0, true};
    alpha_ = {scout, vanguard, medic};

    std::mt19937 rng(seed + 17u);
    const GridPos anchors[4] = {{23, 3}, {20, 7}, {20, 11}, {24, 14}};
    for (int i = 0; i < config_.num_raiders && i < 4; ++i) {
        GridPos p = anchors[i];
        const int dy = static_cast<int>(rng() % 3) - 1;
        const GridPos shifted{p.x, std::clamp(p.y + dy, 2, config_.height - 3)};
        if (map_.IsWalkable(shifted)) {
            p = shifted;
        }
        Soldier grunt{10 + i, Team::Raider, Role::RaiderGrunt, p, 105, 105, 12, 12, 0, 10, 8, 24, 0, true};
        grunt.active_plan = "HoldSector";
        raiders_.push_back(grunt);
    }
}

void TacticalSimulation::SpawnSupplies() {
    supplies_ = {
        SupplyDrop{{6, 6}, false, true},
        SupplyDrop{{15, 4}, false, true},
        SupplyDrop{{15, 13}, false, true},
        SupplyDrop{{6, 11}, true, true},
        SupplyDrop{{16, 9}, true, true},
    };
}

bool TacticalSimulation::IsTileFree(GridPos pos) const noexcept {
    if (!map_.IsWalkable(pos)) {
        return false;
    }
    for (const Soldier& s : alpha_) {
        if (s.alive && s.pos == pos) {
            return false;
        }
    }
    for (const Soldier& r : raiders_) {
        if (r.alive && r.pos == pos) {
            return false;
        }
    }
    return true;
}

const Soldier* TacticalSimulation::FindSoldier(int unit_id) const noexcept {
    for (const Soldier& s : alpha_) {
        if (s.id == unit_id) {
            return &s;
        }
    }
    for (const Soldier& r : raiders_) {
        if (r.id == unit_id) {
            return &r;
        }
    }
    return nullptr;
}

Soldier* TacticalSimulation::FindMutableById(std::vector<Soldier>& group, int id) noexcept {
    for (Soldier& s : group) {
        if (s.id == id) {
            return &s;
        }
    }
    return nullptr;
}

void TacticalSimulation::TryConsumeAdjacentSupply(Soldier& actor) {
    for (SupplyDrop& drop : supplies_) {
        if (!drop.active || actor.pos.ManhattanTo(drop.pos) > 1) {
            continue;
        }
        if (!drop.is_medkit && actor.ammo < actor.max_ammo) {
            actor.ammo = actor.max_ammo;
            drop.active = false;
            return;
        }
        if (drop.is_medkit && actor.hp < actor.max_hp) {
            const int gained = std::min(50, actor.max_hp - actor.hp);
            actor.hp += gained;
            if (actor.team == Team::Alpha) {
                healing_done_ += gained;
            }
            drop.active = false;
            return;
        }
    }
}

void TacticalSimulation::ExecuteCommand(
    Soldier& actor,
    const Command& cmd,
    std::vector<Soldier>& allies,
    std::vector<Soldier>& foes) {
    if (!actor.alive) {
        return;
    }
    if (actor.cooldown > 0) {
        --actor.cooldown;
    }

    if (cmd.type == Command::Type::MoveStep) {
        if (actor.pos.ManhattanTo(cmd.target_pos) == 1 && IsTileFree(cmd.target_pos)) {
            actor.pos = cmd.target_pos;
        }
    } else if (cmd.type == Command::Type::Resupply) {
        TryConsumeAdjacentSupply(actor);
    } else if (cmd.type == Command::Type::HealAlly && actor.med_charges > 0) {
        Soldier* patient = FindMutableById(allies, cmd.target_unit_id);
        if (patient != nullptr && patient->alive && actor.pos.ManhattanTo(patient->pos) <= 2) {
            const int healed = std::min(42, patient->max_hp - patient->hp);
            if (healed > 0) {
                patient->hp += healed;
                --actor.med_charges;
                healing_done_ += healed;
                tracers_.push_back(TracerEvent{actor.pos, patient->pos, true, 3});
            }
        }
    } else if (cmd.type == Command::Type::Shoot && actor.ammo > 0 && actor.cooldown == 0) {
        Soldier* victim = FindMutableById(foes, cmd.target_unit_id);
        if (victim != nullptr && victim->alive &&
            actor.pos.ManhattanTo(victim->pos) <= actor.attack_range &&
            map_.HasLineOfSight(actor.pos, victim->pos)) {
            --actor.ammo;
            actor.cooldown = 2;
            const bool shielded = map_.HasDirectionalCoverAgainst(victim->pos, actor.pos);
            const int dmg = shielded ? std::max(6, (actor.attack_damage * 45) / 100) : actor.attack_damage;
            victim->hp = std::max(0, victim->hp - dmg);
            if (victim->hp == 0) {
                victim->alive = false;
            }
            if (actor.team == Team::Alpha) {
                damage_dealt_ += dmg;
            }
            tracers_.push_back(TracerEvent{actor.pos, victim->pos, false, 2});
        }
    }
}

void TacticalSimulation::Step(const std::vector<Command>& alpha_commands) {
    if (IsFinished()) {
        return;
    }
    for (TracerEvent& tr : tracers_) {
        --tr.ttl;
    }
    tracers_.erase(
        std::remove_if(tracers_.begin(), tracers_.end(), [](const TracerEvent& t) { return t.ttl <= 0; }),
        tracers_.end());

    const std::vector<Command> raider_commands = ComputeRaiderTickCommands(*this, rng_state_);
    for (size_t i = 0; i < alpha_.size() && i < alpha_commands.size(); ++i) {
        ExecuteCommand(alpha_[i], alpha_commands[i], alpha_, raiders_);
    }
    for (size_t i = 0; i < raiders_.size() && i < raider_commands.size(); ++i) {
        ExecuteCommand(raiders_[i], raider_commands[i], raiders_, alpha_);
    }
    ++tick_;
    map_.UpdateThreatField(raiders_);
}

bool TacticalSimulation::IsFinished() const noexcept {
    if (tick_ >= config_.max_ticks) {
        return true;
    }
    const bool any_alpha = std::any_of(alpha_.begin(), alpha_.end(), [](const Soldier& s) { return s.alive; });
    const bool any_raider = std::any_of(raiders_.begin(), raiders_.end(), [](const Soldier& s) { return s.alive; });
    return !any_alpha || !any_raider;
}

MatchSummary TacticalSimulation::GetSummary() const noexcept {
    int alpha_alive = 0;
    for (const Soldier& s : alpha_) {
        if (s.alive) {
            ++alpha_alive;
        }
    }
    int raiders_dead = 0;
    for (const Soldier& r : raiders_) {
        if (!r.alive) {
            ++raiders_dead;
        }
    }
    const bool all_raiders_down = (raiders_dead == static_cast<int>(raiders_.size()));
    return MatchSummary{
        all_raiders_down && alpha_alive > 0,
        tick_,
        alpha_alive,
        raiders_dead,
        damage_dealt_,
        healing_done_};
}

}
