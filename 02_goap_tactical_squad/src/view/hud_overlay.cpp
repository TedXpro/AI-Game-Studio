/**
 * @file hud_overlay.cpp
 * @brief Implementation of Win32 GDI ClearType HUD telemetry text rendering.
 */

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "view/hud_overlay.hpp"
#include "view/scene_painter.hpp"
#include <string>

namespace squad::view {

namespace {

/**
 * @brief Converts Role enum into a fixed-width uppercase badge string.
 */
std::string RoleBadge(sim::Role role) {
    if (role == sim::Role::Scout) {
        return "SCOUT   ";
    }
    if (role == sim::Role::Vanguard) {
        return "VANGUARD";
    }
    return "MEDIC   ";
}

/**
 * @brief Draws an ANSI text label at (x, y) using the specified RGB color.
 */
void DrawLabel(HDC dc, int x, int y, COLORREF color, const std::string& text) {
    SetTextColor(dc, color);
    TextOutA(dc, x, y, text.c_str(), static_cast<int>(text.size()));
}

}

void RenderHudSidebar(
    void* mem_dc,
    void* font_title,
    void* font_body,
    const sim::TacticalSimulation& sim,
    const ai::SquadController& controller,
    const SessionStats& stats,
    bool show_threat,
    bool show_paths,
    bool turbo_mode) {
    HDC dc = static_cast<HDC>(mem_dc);
    SelectObject(dc, static_cast<HGDIOBJ>(font_title));
    DrawLabel(dc, 16, 16, RGB(226, 232, 240),
              ai::StageLabel(controller.Stage()) + "   |   Seed #" +
                  std::to_string(stats.current_seed) + "   Tick " + std::to_string(sim.TickCount()));

    const int sx = ViewportLayout::kSidebarX + 16;
    DrawLabel(dc, sx, 16, RGB(56, 189, 248), "SQUAD GOAP TELEMETRY");

    SelectObject(dc, static_cast<HGDIOBJ>(font_body));
    DrawLabel(dc, sx, 44, RGB(148, 163, 184),
              "Endless Score: " + std::to_string(stats.alpha_victories) + " W / " +
                  std::to_string(stats.battles_completed) + " Battles");
    DrawLabel(dc, sx, 64, RGB(250, 204, 21),
              "Blackboard Raiders Spotted: " +
                  std::to_string(controller.Blackboard().KnownEnemies().size()) +
                  "  Focus ID: " + std::to_string(controller.Blackboard().FocusTargetId()));

    int y = 98;
    for (const sim::Soldier& s : sim.AlphaSquad()) {
        const COLORREF hdr = s.alive ? RGB(125, 211, 252) : RGB(244, 63, 94);
        DrawLabel(dc, sx, y, hdr,
                  RoleBadge(s.role) + "  HP " + std::to_string(s.hp) + "/" +
                      std::to_string(s.max_hp) + "  Ammo " + std::to_string(s.ammo) +
                      "  Med " + std::to_string(s.med_charges));
        DrawLabel(dc, sx, y + 20, RGB(226, 232, 240), "Goal: " + s.active_goal);
        DrawLabel(dc, sx, y + 38, RGB(167, 243, 208), "Plan: " + s.active_plan);
        y += 74;
    }

    int raiders_up = 0;
    for (const sim::Soldier& r : sim.Raiders()) {
        if (r.alive) {
            ++raiders_up;
        }
    }
    DrawLabel(dc, sx, 332, RGB(251, 113, 133),
              "Hostile Raiders Active: " + std::to_string(raiders_up) + " / " +
                  std::to_string(sim.Raiders().size()));

    DrawLabel(dc, sx, 372, RGB(148, 163, 184), "LIVE STAGE HOTKEYS:");
    DrawLabel(dc, sx, 392, RGB(203, 213, 225), "[1] Blind Patrol   [2] Greedy Rush");
    DrawLabel(dc, sx, 410, RGB(203, 213, 225), "[3] Solo GOAP      [4] Squad GOAP");
    DrawLabel(dc, sx, 442, RGB(148, 163, 184), "VIEW & SPEED CONTROLS:");
    DrawLabel(dc, sx, 462, RGB(203, 213, 225),
              std::string("[T] Threat Map: ") + (show_threat ? "ON " : "OFF") +
                  "  [P] A* Paths: " + (show_paths ? "ON" : "OFF"));
    DrawLabel(dc, sx, 480, RGB(203, 213, 225),
              std::string("[SPACE] Speed: ") + (turbo_mode ? "TURBO" : "NORMAL") +
                  "   [R] Next Seed");
    DrawLabel(dc, sx, 498, RGB(148, 163, 184), "[ESC] Exit Visualizer");
}

}
