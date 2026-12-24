/**
 * @file renderer.hpp
 * @brief Native double-buffered Win32 GDI window and live GOAP telemetry HUD interface.
 */

#ifndef AIGAMESTUDIO_VIEW_RENDERER_HPP
#define AIGAMESTUDIO_VIEW_RENDERER_HPP

#include <cstdint>
#include <optional>
#include "ai/squad_controller.hpp"
#include "sim/simulation.hpp"
#include "view/canvas.hpp"

namespace squad::view {

/**
 * @brief Interactive session counters displayed on the endless-evaluation HUD.
 */
struct SessionStats {
    uint32_t current_seed{100u};
    int battles_completed{0};
    int alpha_victories{0};
};

/**
 * @brief Zero-dependency Win32 GDI double-buffered 2D tactical visualizer and input handler.
 */
class Win32Visualizer {
public:
    /**
     * @brief Opens a centered 1240x580 double-buffered graphical window.
     *
     * @param width Client framebuffer width in pixels.
     * @param height Client framebuffer height in pixels.
     */
    Win32Visualizer(int width = 1240, int height = 580);

    /**
     * @brief Releases GDI fonts, DIB section, memory DC, and Win32 window handle.
     */
    ~Win32Visualizer();

    Win32Visualizer(const Win32Visualizer&) = delete;
    Win32Visualizer& operator=(const Win32Visualizer&) = delete;

    /**
     * @brief Pumps pending Win32 window and keyboard messages without blocking.
     *
     * @return True while the window remains open; false once closed or ESC pressed.
     */
    [[nodiscard]] bool PollEvents();

    /**
     * @brief Consumes a user stage hotkey press ([1]-[4]) if one occurred since last poll.
     *
     * @return Optional requested AIStage.
     */
    [[nodiscard]] std::optional<ai::AIStage> ConsumeStageSelection() noexcept;

    /**
     * @brief Consumes a manual battle reset request ([R] key).
     *
     * @return True if reset was requested.
     */
    [[nodiscard]] bool ConsumeResetRequest() noexcept;

    /**
     * @brief Indicates whether turbo tick speed ([SPACE]) is currently active.
     */
    [[nodiscard]] bool IsTurbo() const noexcept { return turbo_mode_; }

    /**
     * @brief Renders the 2D compound scene, live GOAP plans, and HUD text to the window.
     */
    void RenderFrame(
        const sim::TacticalSimulation& sim,
        const ai::SquadController& controller,
        const SessionStats& stats);

    /**
     * @brief Internal Win32 key-down callback invoked by the window procedure.
     */
    void OnKeyDown(unsigned int vk_code) noexcept;

    /**
     * @brief Marks the visualizer closed when WM_CLOSE/WM_DESTROY fires.
     */
    void MarkClosed() noexcept { running_ = false; }

private:
    int width_;
    int height_;
    PixelCanvas canvas_;
    void* hwnd_{nullptr};
    void* mem_dc_{nullptr};
    void* dib_bitmap_{nullptr};
    void* dib_pixels_{nullptr};
    void* font_title_{nullptr};
    void* font_body_{nullptr};
    bool running_{true};
    bool show_threat_{true};
    bool show_paths_{true};
    bool turbo_mode_{false};
    bool reset_requested_{false};
    std::optional<ai::AIStage> pending_stage_{};
};

}

#endif
