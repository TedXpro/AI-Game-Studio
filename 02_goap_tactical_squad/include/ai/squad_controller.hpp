/**
 * @file squad_controller.hpp
 * @brief Four-stage evolutionary AI controller driving Alpha Squad from blind patrol to Squad GOAP.
 */

#ifndef AIGAMESTUDIO_AI_SQUAD_CONTROLLER_HPP
#define AIGAMESTUDIO_AI_SQUAD_CONTROLLER_HPP

#include <cstdint>
#include <string>
#include <vector>
#include "ai/blackboard.hpp"
#include "ai/goap_action.hpp"
#include "ai/goap_planner.hpp"
#include "sim/simulation.hpp"
#include "sim/world_types.hpp"

namespace squad::ai {

/**
 * @brief Progressive AI capability stages selectable live via keys [1]-[4].
 */
enum class AIStage : int {
    Stage1Blind = 1,
    Stage2Greedy = 2,
    Stage3SoloGoap = 3,
    Stage4SquadGoap = 4
};

/**
 * @brief Returns a concise HUD display title for an evolutionary AI capability stage.
 *
 * @param stage Active AI capability level.
 * @return Human-readable stage description string.
 */
[[nodiscard]] inline std::string StageLabel(AIStage stage) {
    switch (stage) {
        case AIStage::Stage1Blind:
            return "Stage 1: Blind Patrol Baseline";
        case AIStage::Stage2Greedy:
            return "Stage 2: Greedy Direct-Rush FSM";
        case AIStage::Stage3SoloGoap:
            return "Stage 3: Uncoordinated Solo GOAP";
        case AIStage::Stage4SquadGoap:
            return "Stage 4: Coordinated Squad GOAP + Blackboard";
    }
    return "Unknown Stage";
}

/**
 * @brief Orchestrates per-tick sensing, GOAP planning, and spatial A* execution for Alpha Squad.
 */
class SquadController {
public:
    /**
     * @brief Constructs a controller initialized at the specified AI stage.
     *
     * @param stage Initial capability stage (defaults to Stage 4).
     */
    explicit SquadController(AIStage stage = AIStage::Stage4SquadGoap);

    /**
     * @brief Switches the active capability stage live during simulation or evaluation.
     *
     * @param stage New capability stage [1..4].
     */
    void SetStage(AIStage stage) noexcept { stage_ = stage; }

    /**
     * @brief Returns the currently active AI capability stage.
     *
     * @return Current AIStage enum value.
     */
    [[nodiscard]] AIStage Stage() const noexcept { return stage_; }

    /**
     * @brief Read-only access to the shared squad blackboard for telemetry rendering.
     *
     * @return Reference to SquadBlackboard.
     */
    [[nodiscard]] const SquadBlackboard& Blackboard() const noexcept { return blackboard_; }

    /**
     * @brief Computes one tick of tactical commands for Alpha Squad and updates HUD telemetry fields.
     *
     * @param sim Mutable simulation reference (updates soldier goal/plan/path telemetry strings).
     * @return Vector of simulation commands aligned with `sim.AlphaSquad()`.
     */
    [[nodiscard]] std::vector<sim::Command> ComputeCommands(sim::TacticalSimulation& sim);

private:
    AIStage stage_;
    SquadBlackboard blackboard_{};
    std::vector<GoapAction> catalog_{};
    uint32_t rng_state_{9001u};

    sim::Command StepStage1Blind(sim::TacticalSimulation& sim, sim::Soldier& self);
    sim::Command StepStage2Greedy(sim::TacticalSimulation& sim, sim::Soldier& self);
    sim::Command StepGoapAgent(sim::TacticalSimulation& sim, sim::Soldier& self, bool coordinated);
};

}

#endif
