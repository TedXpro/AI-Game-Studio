/**
 * @file scene_painter.hpp
 * @brief Renders tactical compound terrain, threat fields, A* paths, and units onto PixelCanvas.
 */

#ifndef AIGAMESTUDIO_VIEW_SCENE_PAINTER_HPP
#define AIGAMESTUDIO_VIEW_SCENE_PAINTER_HPP

#include <algorithm>
#include "ai/blackboard.hpp"
#include "sim/simulation.hpp"
#include "view/canvas.hpp"

namespace squad::view {

/**
 * @brief Layout geometry constants mapping 2D grid tiles onto framebuffer coordinates.
 */
struct ViewportLayout {
    static constexpr int kTileSize = 28;
    static constexpr int kOriginX = 16;
    static constexpr int kOriginY = 52;
    static constexpr int kSidebarX = 816;
};

/**
 * @brief Maps a soldier role and team to its signature RGB tactical icon color.
 *
 * @param soldier Combatant entity.
 * @return Packed 0x00RRGGBB color.
 */
[[nodiscard]] constexpr uint32_t UnitColor(const sim::Soldier& soldier) noexcept {
    if (soldier.team == sim::Team::Raider) {
        return Rgb(244, 63, 94);
    }
    if (soldier.role == sim::Role::Scout) {
        return Rgb(56, 189, 248);
    }
    if (soldier.role == sim::Role::Vanguard) {
        return Rgb(129, 140, 248);
    }
    return Rgb(52, 211, 153);
}

/**
 * @brief Renders terrain, threat heatmap, supplies, paths, units, and tracers to PixelCanvas.
 *
 * @param canvas Target 32-bit pixel buffer.
 * @param sim Read-only tactical simulation snapshot.
 * @param blackboard Shared squad intelligence for focus-target highlighting.
 * @param show_threat True to alpha-blend enemy line-of-sight danger field.
 * @param show_paths True to render each Alpha soldier's planned spatial A* route.
 */
inline void PaintBattlefieldScene(
    PixelCanvas& canvas,
    const sim::TacticalSimulation& sim,
    const ai::SquadBlackboard& blackboard,
    bool show_threat,
    bool show_paths) {
    canvas.Clear(Rgb(13, 17, 23));
    canvas.FillRect(ViewportLayout::kSidebarX, 0, canvas.Width() - ViewportLayout::kSidebarX, canvas.Height(), Rgb(18, 24, 34));
    canvas.FillRect(ViewportLayout::kSidebarX, 0, 2, canvas.Height(), Rgb(45, 58, 78));

    const sim::TacticalMap& map = sim.Map();
    const int ts = ViewportLayout::kTileSize;

    for (int y = 0; y < map.Height(); ++y) {
        for (int x = 0; x < map.Width(); ++x) {
            const sim::GridPos p{x, y};
            const int px = ViewportLayout::kOriginX + x * ts;
            const int py = ViewportLayout::kOriginY + y * ts;

            if (!map.IsWalkable(p)) {
                canvas.FillRect(px, py, ts, ts, Rgb(55, 65, 81));
                canvas.FillRect(px, py, ts, 3, Rgb(84, 98, 120));
                canvas.DrawOutline(px, py, ts, ts, Rgb(35, 43, 56));
                continue;
            }

            canvas.FillRect(px, py, ts, ts, Rgb(22, 28, 38));
            canvas.DrawOutline(px, py, ts, ts, Rgb(30, 38, 50));
            if (map.ProvidesCover(p)) {
                canvas.FillRect(px + 2, py + 2, 4, 4, Rgb(48, 82, 102));
            }
            if (show_threat) {
                const float danger = map.ThreatAt(p);
                if (danger > 0.01f) {
                    canvas.BlendRect(px + 1, py + 1, ts - 2, ts - 2, Rgb(239, 68, 68), danger * 0.42f);
                }
            }
        }
    }

    for (const sim::SupplyDrop& drop : sim.Supplies()) {
        if (!drop.active) {
            continue;
        }
        const int cx = ViewportLayout::kOriginX + drop.pos.x * ts + ts / 2;
        const int cy = ViewportLayout::kOriginY + drop.pos.y * ts + ts / 2;
        if (drop.is_medkit) {
            canvas.FillRect(cx - 6, cy - 2, 12, 4, Rgb(16, 185, 129));
            canvas.FillRect(cx - 2, cy - 6, 4, 12, Rgb(16, 185, 129));
        } else {
            canvas.FillRect(cx - 6, cy - 5, 12, 10, Rgb(234, 179, 8));
            canvas.DrawOutline(cx - 6, cy - 5, 12, 10, Rgb(120, 83, 9));
        }
    }

    if (show_paths) {
        for (const sim::Soldier& a : sim.AlphaSquad()) {
            if (!a.alive || a.planned_path.empty()) {
                continue;
            }
            const uint32_t col = UnitColor(a);
            sim::GridPos prev = a.pos;
            for (const sim::GridPos step : a.planned_path) {
                const int x0 = ViewportLayout::kOriginX + prev.x * ts + ts / 2;
                const int y0 = ViewportLayout::kOriginY + prev.y * ts + ts / 2;
                const int x1 = ViewportLayout::kOriginX + step.x * ts + ts / 2;
                const int y1 = ViewportLayout::kOriginY + step.y * ts + ts / 2;
                canvas.DrawThickLine(x0, y0, x1, y1, 2, col);
                canvas.FillCircle(x1, y1, 2, col);
                prev = step;
            }
        }
    }

    auto draw_group = [&](const std::vector<sim::Soldier>& group) {
        for (const sim::Soldier& u : group) {
            if (!u.alive) {
                continue;
            }
            const int cx = ViewportLayout::kOriginX + u.pos.x * ts + ts / 2;
            const int cy = ViewportLayout::kOriginY + u.pos.y * ts + ts / 2;
            if (u.id == blackboard.FocusTargetId()) {
                canvas.DrawOutline(cx - 11, cy - 11, 22, 22, Rgb(250, 204, 21));
            }
            canvas.FillCircle(cx, cy, 9, Rgb(10, 14, 20));
            canvas.FillCircle(cx, cy, 7, UnitColor(u));

            const int bar_w = 20;
            const int hp_w = std::clamp((u.hp * bar_w) / std::max(1, u.max_hp), 0, bar_w);
            canvas.FillRect(cx - 10, cy - 13, bar_w, 3, Rgb(45, 52, 64));
            const uint32_t hp_col = (u.hp * 2 > u.max_hp) ? Rgb(34, 197, 94) : Rgb(245, 158, 11);
            canvas.FillRect(cx - 10, cy - 13, hp_w, 3, hp_col);
        }
    };
    draw_group(sim.Raiders());
    draw_group(sim.AlphaSquad());

    for (const sim::TracerEvent& tr : sim.Tracers()) {
        const int x0 = ViewportLayout::kOriginX + tr.from.x * ts + ts / 2;
        const int y0 = ViewportLayout::kOriginY + tr.from.y * ts + ts / 2;
        const int x1 = ViewportLayout::kOriginX + tr.to.x * ts + ts / 2;
        const int y1 = ViewportLayout::kOriginY + tr.to.y * ts + ts / 2;
        const uint32_t beam_col = tr.is_heal ? Rgb(52, 211, 153) : Rgb(253, 224, 71);
        canvas.DrawThickLine(x0, y0, x1, y1, 2, beam_col);
    }
}

}

#endif
