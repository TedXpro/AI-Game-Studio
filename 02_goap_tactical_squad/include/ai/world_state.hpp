/**
 * @file world_state.hpp
 * @brief C++20 bitmask symbolic state representation for Goal-Oriented Action Planning.
 */

#ifndef AIGAMESTUDIO_AI_WORLD_STATE_HPP
#define AIGAMESTUDIO_AI_WORLD_STATE_HPP

#include <bit>
#include <cstdint>

namespace squad::ai {

/**
 * @brief Symbolic boolean predicates describing tactical world facts for GOAP planning.
 */
enum class WorldAtom : uint8_t {
    HasAmmo = 0,
    AmmoAvailable = 1,
    SelfWounded = 2,
    MedkitAvailable = 3,
    AllyWounded = 4,
    NearWoundedAlly = 5,
    HasMedCharge = 6,
    EnemyKnown = 7,
    EnemyInSight = 8,
    InCover = 9,
    CoverAvailable = 10,
    TargetEliminated = 11,
    SectorScouted = 12
};

/**
 * @brief Compact 32-bit symbolic state storing active truth values and relevant atom mask.
 */
struct WorldState {
    uint32_t values{0};
    uint32_t care_mask{0};

    /**
     * @brief Assigns a boolean truth value to a symbolic atom and marks it relevant.
     *
     * @param atom Symbolic fact identifier.
     * @param value Desired or observed boolean state.
     */
    constexpr void Set(WorldAtom atom, bool value) noexcept {
        const uint32_t bit = (1u << static_cast<uint8_t>(atom));
        care_mask |= bit;
        if (value) {
            values |= bit;
        } else {
            values &= ~bit;
        }
    }

    /**
     * @brief Reads the current boolean value of a symbolic atom.
     *
     * @param atom Symbolic fact identifier.
     * @return True if the atom bit is set.
     */
    [[nodiscard]] constexpr bool Get(WorldAtom atom) const noexcept {
        const uint32_t bit = (1u << static_cast<uint8_t>(atom));
        return (values & bit) != 0u;
    }
};

/**
 * @brief Checks if current state satisfies all atoms cared about by required.
 *
 * Atoms outside `required.care_mask` are ignored, so an unrelated fact never blocks a match.
 *
 * @param current Concrete symbolic state of the agent.
 * @param required Precondition or goal state specifying required bits via care_mask.
 * @return True if every bit inside required.care_mask matches between current and required.
 */
[[nodiscard]] constexpr bool Satisfies(
    const WorldState &current,
    const WorldState &required) noexcept {
    return (current.values & required.care_mask) == (required.values & required.care_mask);
}

/**
 * @brief Counts how many goal atoms remain unsatisfied for GOAP A* heuristic.
 *
 * Admissible because every catalog action costs at least 1 and changes a single atom.
 *
 * @param current Candidate symbolic state in the planner search tree.
 * @param goal Desired symbolic goal state.
 * @return Number of mismatched bits within goal.care_mask.
 */
[[nodiscard]] constexpr int CountUnsatisfiedAtoms(
    const WorldState &current,
    const WorldState &goal) noexcept {
    const uint32_t diff = (current.values ^ goal.values) & goal.care_mask;
    return std::popcount(diff);
}
}

#endif
