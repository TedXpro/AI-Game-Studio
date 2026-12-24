/**
 * @file tactical_map.cpp
 * @brief Implementation of compound generation, Bresenham LoS, cover, and threat fields.
 */

#include "sim/tactical_map.hpp"
#include <algorithm>
#include <cmath>
#include <random>

namespace squad::sim {

TacticalMap::TacticalMap(int width, int height)
    : width_(width),
      height_(height),
      tiles_(static_cast<size_t>(width * height), TileType::Floor),
      threat_(static_cast<size_t>(width * height), 0.0f) {}

int TacticalMap::Index(GridPos pos) const noexcept {
    return pos.y * width_ + pos.x;
}

bool TacticalMap::InBounds(GridPos pos) const noexcept {
    return pos.x >= 0 && pos.x < width_ && pos.y >= 0 && pos.y < height_;
}

bool TacticalMap::IsWalkable(GridPos pos) const noexcept {
    return InBounds(pos) && tiles_[static_cast<size_t>(Index(pos))] == TileType::Floor;
}

void TacticalMap::PlaceRectWall(int x0, int y0, int w, int h) {
    for (int y = y0; y < y0 + h; ++y) {
        for (int x = x0; x < x0 + w; ++x) {
            const GridPos p{x, y};
            if (InBounds(p)) {
                tiles_[static_cast<size_t>(Index(p))] = TileType::Wall;
            }
        }
    }
}

void TacticalMap::BuildCompoundLayout(uint32_t seed) {
    std::fill(tiles_.begin(), tiles_.end(), TileType::Floor);
    std::fill(threat_.begin(), threat_.end(), 0.0f);

    for (int x = 0; x < width_; ++x) {
        PlaceRectWall(x, 0, 1, 1);
        PlaceRectWall(x, height_ - 1, 1, 1);
    }
    for (int y = 0; y < height_; ++y) {
        PlaceRectWall(0, y, 1, 1);
        PlaceRectWall(width_ - 1, y, 1, 1);
    }

    std::mt19937 rng(seed);
    const int shift = static_cast<int>(rng() % 2);

    PlaceRectWall(7, 3 + shift, 2, 3);
    PlaceRectWall(7, 11 - shift, 2, 3);
    PlaceRectWall(13, 2, 2, 4);
    PlaceRectWall(13, 8, 2, 2);
    PlaceRectWall(13, 12, 2, 4);
    PlaceRectWall(19, 4 - shift, 2, 3);
    PlaceRectWall(19, 11 + shift, 2, 3);
    PlaceRectWall(10, 7, 1, 2);
    PlaceRectWall(17, 9, 1, 2);
}

bool TacticalMap::HasLineOfSight(GridPos from, GridPos to) const noexcept {
    if (!InBounds(from) || !InBounds(to)) {
        return false;
    }
    int x0 = from.x;
    int y0 = from.y;
    const int x1 = to.x;
    const int y1 = to.y;

    const int dx = std::abs(x1 - x0);
    const int dy = -std::abs(y1 - y0);
    const int sx = (x0 < x1) ? 1 : -1;
    const int sy = (y0 < y1) ? 1 : -1;
    int err = dx + dy;

    while (true) {
        const GridPos cur{x0, y0};
        if (cur != from && cur != to && !IsWalkable(cur)) {
            return false;
        }
        if (x0 == x1 && y0 == y1) {
            break;
        }
        const int e2 = 2 * err;
        if (e2 >= dy) {
            err += dy;
            x0 += sx;
        }
        if (e2 <= dx) {
            err += dx;
            y0 += sy;
        }
    }
    return true;
}

bool TacticalMap::ProvidesCover(GridPos pos) const noexcept {
    if (!IsWalkable(pos)) {
        return false;
    }
    constexpr GridPos kDirs[4] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (const GridPos d : kDirs) {
        const GridPos adj{pos.x + d.x, pos.y + d.y};
        if (InBounds(adj) && adj.x > 0 && adj.x < width_ - 1 && adj.y > 0 &&
            adj.y < height_ - 1 && !IsWalkable(adj)) {
            return true;
        }
    }
    return false;
}

bool TacticalMap::HasDirectionalCoverAgainst(GridPos defender_pos, GridPos attacker_pos) const noexcept {
    if (!IsWalkable(defender_pos)) {
        return false;
    }
    const int vx = attacker_pos.x - defender_pos.x;
    const int vy = attacker_pos.y - defender_pos.y;
    constexpr GridPos kDirs[4] = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
    for (const GridPos d : kDirs) {
        const GridPos adj{defender_pos.x + d.x, defender_pos.y + d.y};
        if (InBounds(adj) && !IsWalkable(adj)) {
            if (d.x * vx + d.y * vy > 0) {
                return true;
            }
        }
    }
    return false;
}

void TacticalMap::UpdateThreatField(const std::vector<Soldier>& enemies) {
    std::fill(threat_.begin(), threat_.end(), 0.0f);
    for (int y = 1; y < height_ - 1; ++y) {
        for (int x = 1; x < width_ - 1; ++x) {
            const GridPos tile{x, y};
            if (!IsWalkable(tile)) {
                continue;
            }
            float raw_danger = 0.0f;
            for (const Soldier& enemy : enemies) {
                if (!enemy.alive || enemy.ammo <= 0) {
                    continue;
                }
                const int dist = tile.ManhattanTo(enemy.pos);
                if (dist <= enemy.attack_range + 2 && HasLineOfSight(enemy.pos, tile)) {
                    const float shielded = HasDirectionalCoverAgainst(tile, enemy.pos) ? 0.35f : 1.0f;
                    raw_danger += 0.45f * shielded;
                }
            }
            threat_[static_cast<size_t>(Index(tile))] = std::min(1.0f, raw_danger);
        }
    }
}

float TacticalMap::ThreatAt(GridPos pos) const noexcept {
    if (!InBounds(pos)) {
        return 1.0f;
    }
    return threat_[static_cast<size_t>(Index(pos))];
}

}
