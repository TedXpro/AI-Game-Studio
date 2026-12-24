/**
 * @file world_types.hpp
 * @brief Core value types, entity structs, and deterministic constants for Tactical Squad.
 */

#ifndef AIGAMESTUDIO_SIM_WORLD_TYPES_HPP
#define AIGAMESTUDIO_SIM_WORLD_TYPES_HPP

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace squad::sim {

/**
 * @brief Discrete 2D tile coordinate on the tactical battlefield grid.
 */
struct GridPos {
    int x{0};
    int y{0};

    /**
     * @brief Tests exact coordinate equality between two grid positions.
     *
     * @param other Position to compare against.
     * @return True if both coordinates match.
     */
    [[nodiscard]] constexpr bool operator==(const GridPos& other) const noexcept {
        return x == other.x && y == other.y;
    }

    /**
     * @brief Tests coordinate inequality between two grid positions.
     *
     * @param other Position to compare against.
     * @return True if either coordinate differs.
     */
    [[nodiscard]] constexpr bool operator!=(const GridPos& other) const noexcept {
        return !(*this == other);
    }

    /**
     * @brief Computes L1 grid step distance to another position.
     *
     * @param other Target grid cell.
     * @return Sum of horizontal and vertical tile deltas.
     */
    [[nodiscard]] constexpr int ManhattanTo(GridPos other) const noexcept {
        const int dx = (x > other.x) ? (x - other.x) : (other.x - x);
        const int dy = (y > other.y) ? (y - other.y) : (other.y - y);
        return dx + dy;
    }
};

/**
 * @brief Faction identifier separating autonomous squad agents from hostile raiders.
 */
enum class Team : uint8_t {
    Alpha = 0,
    Raider = 1
};

/**
 * @brief Specialized tactical combat archetype governing stats and planning goals.
 */
enum class Role : uint8_t {
    Scout = 0,
    Vanguard = 1,
    Medic = 2,
    RaiderGrunt = 3
};

/**
 * @brief Static terrain cell classification on the compound map.
 */
enum class TileType : uint8_t {
    Floor = 0,
    Wall = 1
};

/**
 * @brief Consumable battlefield pickup restoring ammunition or health.
 */
struct SupplyDrop {
    GridPos pos{};
    bool is_medkit{false};
    bool active{true};
};

/**
 * @brief Visual weapon fire or medical beam trace emitted during a combat tick.
 */
struct TracerEvent {
    GridPos from{};
    GridPos to{};
    bool is_heal{false};
    int ttl{3};
};

/**
 * @brief Complete state of a single autonomous combatant on the battlefield.
 */
struct Soldier {
    int id{0};
    Team team{Team::Alpha};
    Role role{Role::Vanguard};
    GridPos pos{};
    int hp{100};
    int max_hp{100};
    int ammo{6};
    int max_ammo{6};
    int med_charges{0};
    int vision_range{10};
    int attack_range{8};
    int attack_damage{24};
    int cooldown{0};
    bool alive{true};
    std::string active_goal{"Idle"};
    std::string active_plan{"None"};
    std::vector<GridPos> planned_path{};
};

/**
 * @brief Discrete simulation command produced by an AI controller for one tick.
 */
struct Command {
    /**
     * @brief Atomic simulation action category executed during a tick.
     */
    enum class Type : uint8_t {
        Wait = 0,
        MoveStep = 1,
        Shoot = 2,
        Resupply = 3,
        HealAlly = 4
    };

    Type type{Type::Wait};
    GridPos target_pos{};
    int target_unit_id{-1};
};

/**
 * @brief Immutable arena sizing and match horizon configuration.
 */
struct SimConfig {
    int width{28};
    int height{18};
    int max_ticks{220};
    int num_raiders{4};
};

}

#endif
