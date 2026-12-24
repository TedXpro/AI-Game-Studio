/**
 * @file simulation.hpp
 * @brief Deterministic tactical squad combat simulation, cover damage rules, and Raider AI.
 */

#ifndef AIGAMESTUDIO_SIM_SIMULATION_HPP
#define AIGAMESTUDIO_SIM_SIMULATION_HPP

#include <cstdint>
#include <optional>
#include <vector>
#include "sim/tactical_map.hpp"
#include "sim/world_types.hpp"

namespace squad::sim {

/**
 * @brief Summary outcome metrics recorded when a tactical skirmish concludes.
 */
struct MatchSummary {
    bool alpha_won{false};
    int ticks_elapsed{0};
    int alpha_alive{0};
    int raiders_eliminated{0};
    int total_damage_dealt{0};
    int total_healing_done{0};
};

/**
 * @brief Headless tick-based tactical squad simulation independent of UI or GOAP headers.
 */
class TacticalSimulation {
public:
    /**
     * @brief Constructs a simulation arena with the specified configuration and seed.
     *
     * @param config Grid dimensions, tick cap, and enemy force size.
     * @param seed Deterministic PRNG seed.
     */
    explicit TacticalSimulation(SimConfig config = SimConfig{}, uint32_t seed = 42);

    /**
     * @brief Resets terrain, squad rosters, and supply crates for a new seeded battle.
     *
     * @param seed Deterministic scenario seed.
     */
    void Reset(uint32_t seed);

    /**
     * @brief Advances one combat tick given Alpha Squad commands and internal Raider commands.
     *
     * @param alpha_commands One command per Alpha Squad member (indexed 0..alpha_size-1).
     */
    void Step(const std::vector<Command>& alpha_commands);

    /**
     * @brief Indicates whether either team is eliminated or max_ticks is reached.
     *
     * @return True if the battle has concluded.
     */
    [[nodiscard]] bool IsFinished() const noexcept;

    /**
     * @brief Computes end-of-match statistics and winner determination.
     *
     * @return Populated MatchSummary struct.
     */
    [[nodiscard]] MatchSummary GetSummary() const noexcept;

    /**
     * @brief Checks if a grid cell is walkable and unoccupied by any living soldier.
     *
     * @param pos Tile coordinate to test.
     * @return True if free to enter.
     */
    [[nodiscard]] bool IsTileFree(GridPos pos) const noexcept;

    /**
     * @brief Looks up a soldier pointer by unique ID across both teams.
     *
     * @param unit_id Unique soldier identifier.
     * @return Pointer to Soldier if found, else nullptr.
     */
    [[nodiscard]] const Soldier* FindSoldier(int unit_id) const noexcept;

    [[nodiscard]] const TacticalMap& Map() const noexcept { return map_; }
    [[nodiscard]] const std::vector<Soldier>& AlphaSquad() const noexcept { return alpha_; }
    [[nodiscard]] std::vector<Soldier>& AlphaSquadMutable() noexcept { return alpha_; }
    [[nodiscard]] const std::vector<Soldier>& Raiders() const noexcept { return raiders_; }
    [[nodiscard]] const std::vector<SupplyDrop>& Supplies() const noexcept { return supplies_; }
    [[nodiscard]] const std::vector<TracerEvent>& Tracers() const noexcept { return tracers_; }
    [[nodiscard]] int TickCount() const noexcept { return tick_; }
    [[nodiscard]] const SimConfig& Config() const noexcept { return config_; }

private:
    SimConfig config_;
    TacticalMap map_;
    std::vector<Soldier> alpha_;
    std::vector<Soldier> raiders_;
    std::vector<SupplyDrop> supplies_;
    std::vector<TracerEvent> tracers_;
    uint32_t rng_state_{42};
    int tick_{0};
    int damage_dealt_{0};
    int healing_done_{0};

    void SpawnSquads(uint32_t seed);
    void SpawnSupplies();
    void ExecuteCommand(Soldier& actor, const Command& cmd, std::vector<Soldier>& allies, std::vector<Soldier>& foes);
    void TryConsumeAdjacentSupply(Soldier& actor);
    Soldier* FindMutableById(std::vector<Soldier>& group, int id) noexcept;
};

}

#endif
