/**
 * @file tactical_map.hpp
 * @brief Grid terrain, Bresenham line-of-sight, cover queries, and threat fields.
 */

#ifndef AIGAMESTUDIO_SIM_TACTICAL_MAP_HPP
#define AIGAMESTUDIO_SIM_TACTICAL_MAP_HPP

#include <cstdint>
#include <vector>
#include "sim/world_types.hpp"

namespace squad::sim {

/**
 * @brief Represents static bunker walls, cover geometry, and dynamic enemy sight danger.
 */
class TacticalMap {
public:
    /**
     * @brief Constructs an empty floor map with the specified dimensions.
     *
     * @param width Grid width in tiles.
     * @param height Grid height in tiles.
     */
    TacticalMap(int width = 28, int height = 18);

    /**
     * @brief Generates a deterministic symmetric-cover compound layout from a seed.
     *
     * @param seed Random seed controlling interior pillar variations.
     */
    void BuildCompoundLayout(uint32_t seed);

    /**
     * @brief Checks whether coordinates lie strictly inside map bounds.
     *
     * @param pos Candidate grid coordinate.
     * @return True if inside [0, width) x [0, height).
     */
    [[nodiscard]] bool InBounds(GridPos pos) const noexcept;

    /**
     * @brief Checks whether a tile is inside bounds and walkable floor.
     *
     * @param pos Candidate grid coordinate.
     * @return True if walkable floor tile.
     */
    [[nodiscard]] bool IsWalkable(GridPos pos) const noexcept;

    /**
     * @brief Evaluates unobstructed line-of-sight between two grid tiles via Bresenham traversal.
     *
     * @param from Origin tile.
     * @param to Target tile.
     * @return True if no Wall tile blocks the segment between origin and target.
     */
    [[nodiscard]] bool HasLineOfSight(GridPos from, GridPos to) const noexcept;

    /**
     * @brief Checks if a walkable tile touches at least one adjacent orthogonal wall.
     *
     * @param pos Walkable tile to inspect.
     * @return True if adjacent to cover geometry.
     */
    [[nodiscard]] bool ProvidesCover(GridPos pos) const noexcept;

    /**
     * @brief Checks if an adjacent wall lies in the hemisphere facing an incoming threat.
     *
     * @param defender_pos Tile occupied by the defending unit.
     * @param attacker_pos Tile occupied by the firing unit.
     * @return True if directional wall cover shields the defender.
     */
    [[nodiscard]] bool HasDirectionalCoverAgainst(GridPos defender_pos, GridPos attacker_pos) const noexcept;

    /**
     * @brief Recomputes normalized [0.0, 1.0] enemy exposure danger across every floor tile.
     *
     * @param enemies List of hostile combatants whose sightlines project danger.
     */
    void UpdateThreatField(const std::vector<Soldier>& enemies);

    /**
     * @brief Queries the current normalized enemy exposure threat at a tile.
     *
     * @param pos Grid tile to query.
     * @return Normalized danger value in [0.0, 1.0].
     */
    [[nodiscard]] float ThreatAt(GridPos pos) const noexcept;

    /**
     * @brief Returns grid width in tiles.
     *
     * @return Map width.
     */
    [[nodiscard]] int Width() const noexcept { return width_; }

    /**
     * @brief Returns grid height in tiles.
     *
     * @return Map height.
     */
    [[nodiscard]] int Height() const noexcept { return height_; }

private:
    int width_;
    int height_;
    std::vector<TileType> tiles_;
    std::vector<float> threat_;

    [[nodiscard]] int Index(GridPos pos) const noexcept;
    void PlaceRectWall(int x0, int y0, int w, int h);
};

}

#endif
