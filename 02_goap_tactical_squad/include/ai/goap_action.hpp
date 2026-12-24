/**
 * @file goap_action.hpp
 * @brief Symbolic GOAP action definition and tactical squad action catalog.
 */

#ifndef AIGAMESTUDIO_AI_GOAP_ACTION_HPP
#define AIGAMESTUDIO_AI_GOAP_ACTION_HPP

#include <string>
#include <vector>
#include "ai/world_state.hpp"

namespace squad::ai {

/**
 * @brief High-level tactical operator linking symbolic preconditions to world effects.
 */
struct GoapAction {
    std::string name{};
    WorldState preconditions{};
    WorldState effects{};
    float cost{1.0f};
};

/**
 * @brief Builds the reusable catalog of symbolic GOAP operators for Alpha Squad roles.
 *
 * @return Vector of modular GOAP actions used by the planner.
 */
[[nodiscard]] inline std::vector<GoapAction> BuildSquadActionCatalog() {
    std::vector<GoapAction> actions;

    GoapAction resupply{"ResupplyAmmo", {}, {}, 2.5f};
    resupply.preconditions.Set(WorldAtom::AmmoAvailable, true);
    resupply.effects.Set(WorldAtom::HasAmmo, true);
    actions.push_back(resupply);

    GoapAction self_heal{"UseMedkit", {}, {}, 2.0f};
    self_heal.preconditions.Set(WorldAtom::SelfWounded, true);
    self_heal.preconditions.Set(WorldAtom::MedkitAvailable, true);
    self_heal.effects.Set(WorldAtom::SelfWounded, false);
    actions.push_back(self_heal);

    GoapAction move_ally{"RouteToAlly", {}, {}, 2.0f};
    move_ally.preconditions.Set(WorldAtom::AllyWounded, true);
    move_ally.preconditions.Set(WorldAtom::HasMedCharge, true);
    move_ally.effects.Set(WorldAtom::NearWoundedAlly, true);
    actions.push_back(move_ally);

    GoapAction heal_ally{"HealTeammate", {}, {}, 1.0f};
    heal_ally.preconditions.Set(WorldAtom::AllyWounded, true);
    heal_ally.preconditions.Set(WorldAtom::NearWoundedAlly, true);
    heal_ally.preconditions.Set(WorldAtom::HasMedCharge, true);
    heal_ally.effects.Set(WorldAtom::AllyWounded, false);
    actions.push_back(heal_ally);

    GoapAction advance{"FlankEnemy", {}, {}, 2.2f};
    advance.preconditions.Set(WorldAtom::EnemyKnown, true);
    advance.preconditions.Set(WorldAtom::HasAmmo, true);
    advance.effects.Set(WorldAtom::EnemyInSight, true);
    actions.push_back(advance);

    GoapAction cover{"TakeCover", {}, {}, 1.4f};
    cover.preconditions.Set(WorldAtom::EnemyKnown, true);
    cover.preconditions.Set(WorldAtom::CoverAvailable, true);
    cover.effects.Set(WorldAtom::InCover, true);
    actions.push_back(cover);

    GoapAction suppress{"FireFromCover", {}, {}, 1.5f};
    suppress.preconditions.Set(WorldAtom::EnemyInSight, true);
    suppress.preconditions.Set(WorldAtom::HasAmmo, true);
    suppress.preconditions.Set(WorldAtom::InCover, true);
    suppress.effects.Set(WorldAtom::TargetEliminated, true);
    actions.push_back(suppress);

    GoapAction exposed_fire{"ExposedFire", {}, {}, 9.5f};
    exposed_fire.preconditions.Set(WorldAtom::EnemyInSight, true);
    exposed_fire.preconditions.Set(WorldAtom::HasAmmo, true);
    exposed_fire.effects.Set(WorldAtom::TargetEliminated, true);
    actions.push_back(exposed_fire);

    GoapAction recon{"ReconSweep", {}, {}, 2.0f};
    recon.effects.Set(WorldAtom::SectorScouted, true);
    actions.push_back(recon);

    return actions;
}

}

#endif
