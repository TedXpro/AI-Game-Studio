/**
 * @file hud_overlay.hpp
 * @brief ClearType telemetry text sidebar renderer for the Win32 tactical visualizer.
 */

#ifndef AIGAMESTUDIO_VIEW_HUD_OVERLAY_HPP
#define AIGAMESTUDIO_VIEW_HUD_OVERLAY_HPP

#include "ai/squad_controller.hpp"
#include "sim/simulation.hpp"
#include "view/renderer.hpp"

namespace squad::view {

/**
 * @brief Renders live GOAP goals, plans, Blackboard sightings, and hotkey controls onto a GDI DC.
 *
 * @param mem_dc Opaque Win32 HDC for the offscreen double-buffer.
 * @param font_title Opaque HFONT for bold headers.
 * @param font_body Opaque HFONT for monospace telemetry lines.
 * @param sim Tactical simulation snapshot.
 * @param controller Active SquadController.
 * @param stats Endless evaluation session counters.
 * @param show_threat Current threat heatmap toggle state.
 * @param show_paths Current A* path overlay toggle state.
 * @param turbo_mode Current turbo speed toggle state.
 */
void RenderHudSidebar(
    void* mem_dc,
    void* font_title,
    void* font_body,
    const sim::TacticalSimulation& sim,
    const ai::SquadController& controller,
    const SessionStats& stats,
    bool show_threat,
    bool show_paths,
    bool turbo_mode);

}

#endif
