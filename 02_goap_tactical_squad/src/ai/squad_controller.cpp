/**
 * @file squad_controller.cpp
 * @brief Implementation of Stages 1-4 tactical decision loops and GOAP operator execution.
 */

#include "ai/squad_controller.hpp"
#include "ai/pathfinder.hpp"
#include "ai/tactical_queries.hpp"
#include <algorithm>

namespace squad::ai {

namespace {

/**
 * @brief Joins a synthesized GOAP action list with arrow separators for live HUD display.
 */
std::string FormatPlanChain(const GoapPlan& plan) {
    std::string out;
    for (size_t i = 0; i < plan.actions.size(); ++i) {
        if (i > 0) {
            out += " -> ";
        }
        out += plan.actions[i];
    }
    return out;
}

/**
 * @brief Routes an agent one step toward destination using Threat-Aware A* and records HUD path.
 */
sim::Command RouteToward(
    const sim::TacticalSimulation& sim,
    sim::Soldier& self,
    sim::GridPos dest,
    float threat_weight) {
    if (self.pos == dest) {
        self.planned_path.clear();
        return sim::Command{sim::Command::Type::Wait, self.pos, -1};
    }
    self.planned_path = FindTacticalPath(
        sim.Map(), self.pos, dest, CollectOccupiedTiles(sim, self.id), threat_weight);
    if (!self.planned_path.empty() && sim.IsTileFree(self.planned_path.front())) {
        return sim::Command{sim::Command::Type::MoveStep, self.planned_path.front(), -1};
    }
    return sim::Command{sim::Command::Type::Wait, self.pos, -1};
}

}

SquadController::SquadController(AIStage stage)
    : stage_(stage), catalog_(BuildSquadActionCatalog()) {}

std::vector<sim::Command> SquadController::ComputeCommands(sim::TacticalSimulation& sim) {
    blackboard_.ResetTick();
    blackboard_.UpdateIntel(sim, stage_ == AIStage::Stage4SquadGoap);

    std::vector<sim::Soldier>& squad = sim.AlphaSquadMutable();
    std::vector<sim::Command> commands(squad.size());

    for (size_t i = 0; i < squad.size(); ++i) {
        if (!squad[i].alive) {
            squad[i].active_goal = "Down";
            squad[i].active_plan = "KIA";
            squad[i].planned_path.clear();
            continue;
        }
        if (stage_ == AIStage::Stage1Blind) {
            commands[i] = StepStage1Blind(sim, squad[i]);
        } else if (stage_ == AIStage::Stage2Greedy) {
            commands[i] = StepStage2Greedy(sim, squad[i]);
        } else if (stage_ == AIStage::Stage3SoloGoap) {
            commands[i] = StepGoapAgent(sim, squad[i], false);
        } else {
            commands[i] = StepGoapAgent(sim, squad[i], true);
        }
    }
    return commands;
}

sim::Command SquadController::StepStage1Blind(sim::TacticalSimulation& sim, sim::Soldier& self) {
    self.active_goal = "RandomPatrol";
    self.active_plan = "Wander";
    self.planned_path.clear();

    const sim::Soldier* visible = SelectTargetEnemy(sim, self, blackboard_, false);
    if (visible != nullptr && self.ammo > 0 && self.cooldown == 0 &&
        self.pos.ManhattanTo(visible->pos) <= self.attack_range) {
        self.active_plan = "SnapShot";
        return sim::Command{sim::Command::Type::Shoot, visible->pos, visible->id};
    }

    constexpr sim::GridPos kDirs[4] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    rng_state_ = rng_state_ * 1664525u + 1013904223u;
    const sim::GridPos d = kDirs[(rng_state_ >> 16) % 4];
    const sim::GridPos next{self.pos.x + d.x, self.pos.y + d.y};
    if (sim.IsTileFree(next)) {
        return sim::Command{sim::Command::Type::MoveStep, next, -1};
    }
    return sim::Command{sim::Command::Type::Wait, self.pos, -1};
}

sim::Command SquadController::StepStage2Greedy(sim::TacticalSimulation& sim, sim::Soldier& self) {
    self.active_goal = "GreedyRush";
    const sim::Soldier* nearest = nullptr;
    int best_dist = 9999;
    for (const sim::Soldier& r : sim.Raiders()) {
        if (r.alive && self.pos.ManhattanTo(r.pos) < best_dist) {
            best_dist = self.pos.ManhattanTo(r.pos);
            nearest = &r;
        }
    }
    if (nearest == nullptr) {
        self.active_plan = "Idle";
        return sim::Command{sim::Command::Type::Wait, self.pos, -1};
    }
    if (self.ammo > 0 && best_dist <= self.attack_range &&
        sim.Map().HasLineOfSight(self.pos, nearest->pos)) {
        self.active_plan = "OpenFire";
        self.planned_path.clear();
        return sim::Command{sim::Command::Type::Shoot, nearest->pos, nearest->id};
    }
    self.active_plan = "DirectCharge";
    return RouteToward(sim, self, nearest->pos, 0.0f);
}

sim::Command SquadController::StepGoapAgent(
    sim::TacticalSimulation& sim,
    sim::Soldier& self,
    bool coordinated) {
    const sim::Soldier* enemy = SelectTargetEnemy(sim, self, blackboard_, coordinated);
    const auto ammo_drop = FindNearestSupply(sim, self.pos, false);
    const auto med_drop = FindNearestSupply(sim, self.pos, true);
    const sim::Soldier* patient =
        (coordinated && self.role == sim::Role::Medic && blackboard_.TriageAllyId() >= 0 &&
         blackboard_.TriageAllyId() != self.id)
            ? sim.FindSoldier(blackboard_.TriageAllyId())
            : nullptr;
    const auto cover_tile = (enemy != nullptr)
        ? FindBestFiringTile(sim, self, enemy->pos, blackboard_, true, coordinated)
        : std::nullopt;

    WorldState ws{};
    ws.Set(WorldAtom::HasAmmo, self.ammo > 0);
    ws.Set(WorldAtom::AmmoAvailable, ammo_drop.has_value());
    ws.Set(WorldAtom::SelfWounded, self.hp * 100 <= self.max_hp * 45);
    ws.Set(WorldAtom::MedkitAvailable, med_drop.has_value());
    ws.Set(WorldAtom::AllyWounded, patient != nullptr && patient->alive);
    ws.Set(WorldAtom::NearWoundedAlly, patient != nullptr && self.pos.ManhattanTo(patient->pos) <= 2);
    ws.Set(WorldAtom::HasMedCharge, self.med_charges > 0);
    ws.Set(WorldAtom::EnemyKnown, enemy != nullptr);
    ws.Set(WorldAtom::EnemyInSight,
           enemy != nullptr && self.pos.ManhattanTo(enemy->pos) <= self.attack_range &&
               sim.Map().HasLineOfSight(self.pos, enemy->pos));
    ws.Set(WorldAtom::InCover,
           enemy != nullptr && sim.Map().HasDirectionalCoverAgainst(self.pos, enemy->pos));
    ws.Set(WorldAtom::CoverAvailable, cover_tile.has_value());
    ws.Set(WorldAtom::TargetEliminated, false);
    ws.Set(WorldAtom::SectorScouted, false);

    WorldState goal{};
    if (ws.Get(WorldAtom::SelfWounded) && ws.Get(WorldAtom::MedkitAvailable)) {
        self.active_goal = "SurviveMedkit";
        goal.Set(WorldAtom::SelfWounded, false);
    } else if (ws.Get(WorldAtom::AllyWounded) && ws.Get(WorldAtom::HasMedCharge)) {
        self.active_goal = "TriageSquad";
        goal.Set(WorldAtom::AllyWounded, false);
    } else if (!ws.Get(WorldAtom::HasAmmo) && ws.Get(WorldAtom::AmmoAvailable)) {
        self.active_goal = "ReloadSupply";
        goal.Set(WorldAtom::HasAmmo, true);
    } else if (ws.Get(WorldAtom::EnemyKnown) &&
               (ws.Get(WorldAtom::HasAmmo) || ws.Get(WorldAtom::AmmoAvailable))) {
        self.active_goal = "EliminateThreat";
        goal.Set(WorldAtom::TargetEliminated, true);
    } else {
        self.active_goal = "SweepCompound";
        goal.Set(WorldAtom::SectorScouted, true);
    }

    const GoapPlan plan = PlanActionSequence(ws, goal, catalog_);
    if (!plan.Valid()) {
        self.active_plan = "HoldPosition";
        self.planned_path.clear();
        return sim::Command{sim::Command::Type::Wait, self.pos, -1};
    }

    self.active_plan = FormatPlanChain(plan);
    const std::string& act = plan.actions.front();
    const float threat_w = coordinated ? 5.0f : 1.0f;

    if (act == "ResupplyAmmo" && ammo_drop.has_value()) {
        if (self.pos.ManhattanTo(*ammo_drop) <= 1) {
            return sim::Command{sim::Command::Type::Resupply, *ammo_drop, -1};
        }
        return RouteToward(sim, self, *ammo_drop, threat_w);
    }
    if (act == "UseMedkit" && med_drop.has_value()) {
        if (self.pos.ManhattanTo(*med_drop) <= 1) {
            return sim::Command{sim::Command::Type::Resupply, *med_drop, -1};
        }
        return RouteToward(sim, self, *med_drop, threat_w);
    }
    if (act == "RouteToAlly" && patient != nullptr) {
        return RouteToward(sim, self, patient->pos, threat_w);
    }
    if (act == "HealTeammate" && patient != nullptr) {
        self.planned_path.clear();
        return sim::Command{sim::Command::Type::HealAlly, patient->pos, patient->id};
    }
    if (act == "TakeCover" && cover_tile.has_value()) {
        if (coordinated) {
            blackboard_.ReserveTile(*cover_tile);
        }
        return RouteToward(sim, self, *cover_tile, threat_w);
    }
    if (act == "FlankEnemy" && enemy != nullptr) {
        const auto fire_spot = FindBestFiringTile(sim, self, enemy->pos, blackboard_, false, coordinated);
        const sim::GridPos dest = fire_spot.value_or(enemy->pos);
        if (coordinated) {
            blackboard_.ReserveTile(dest);
        }
        return RouteToward(sim, self, dest, threat_w);
    }
    if ((act == "FireFromCover" || act == "ExposedFire") && enemy != nullptr) {
        if (coordinated) {
            blackboard_.ReserveTile(self.pos);
        }
        self.planned_path.clear();
        return sim::Command{sim::Command::Type::Shoot, enemy->pos, enemy->id};
    }
    return RouteToward(sim, self, SelectReconWaypoint(sim, self), threat_w);
}

}
