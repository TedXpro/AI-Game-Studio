/**
 * @file renderer.cpp
 * @brief Win32 GDI double-buffered window lifecycle, event loop, and frame blit implementation.
 */

#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "view/hud_overlay.hpp"
#include "view/renderer.hpp"
#include "view/scene_painter.hpp"
#include <cstring>

namespace squad::view {

namespace {

/**
 * @brief Win32 window procedure forwarding close and non-repeating key-down events.
 */
LRESULT CALLBACK SquadWndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    if (msg == WM_CREATE) {
        const auto* cs = reinterpret_cast<const CREATESTRUCTA*>(lp);
        SetWindowLongPtrA(hwnd, GWLP_USERDATA, reinterpret_cast<LONG_PTR>(cs->lpCreateParams));
        return 0;
    }
    auto* self = reinterpret_cast<Win32Visualizer*>(GetWindowLongPtrA(hwnd, GWLP_USERDATA));
    if (msg == WM_CLOSE || msg == WM_DESTROY) {
        if (self != nullptr) {
            self->MarkClosed();
        }
        PostQuitMessage(0);
        return 0;
    }
    if (msg == WM_KEYDOWN && (lp & 0x40000000L) == 0 && self != nullptr) {
        self->OnKeyDown(static_cast<unsigned int>(wp));
        return 0;
    }
    return DefWindowProcA(hwnd, msg, wp, lp);
}

}

Win32Visualizer::Win32Visualizer(int width, int height)
    : width_(width), height_(height), canvas_(width, height) {
    WNDCLASSA wc{};
    wc.lpfnWndProc = SquadWndProc;
    wc.hInstance = GetModuleHandleA(nullptr);
    wc.hCursor = LoadCursor(nullptr, IDC_ARROW);
    wc.lpszClassName = "AIGameStudioGoapWnd";
    RegisterClassA(&wc);

    RECT rect{0, 0, width_, height_};
    const DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    AdjustWindowRect(&rect, style, FALSE);

    HWND wnd = CreateWindowExA(
        0, wc.lpszClassName,
        "AI Game Studio - 02: GOAP Tactical Squad (Keys [1]-[4] Live AI Stages)",
        style, CW_USEDEFAULT, CW_USEDEFAULT,
        rect.right - rect.left, rect.bottom - rect.top,
        nullptr, nullptr, wc.hInstance, this);
    hwnd_ = wnd;

    HDC screen_dc = GetDC(wnd);
    HDC mem = CreateCompatibleDC(screen_dc);
    ReleaseDC(wnd, screen_dc);
    mem_dc_ = mem;

    BITMAPINFO bmi{};
    bmi.bmiHeader.biSize = sizeof(BITMAPINFOHEADER);
    bmi.bmiHeader.biWidth = width_;
    bmi.bmiHeader.biHeight = -height_;
    bmi.bmiHeader.biPlanes = 1;
    bmi.bmiHeader.biBitCount = 32;
    bmi.bmiHeader.biCompression = BI_RGB;

    HBITMAP dib = CreateDIBSection(mem, &bmi, DIB_RGB_COLORS, &dib_pixels_, nullptr, 0);
    SelectObject(mem, dib);
    dib_bitmap_ = dib;

    font_title_ = CreateFontA(19, 0, 0, 0, FW_BOLD, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                              OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                              FIXED_PITCH | FF_MODERN, "Consolas");
    font_body_ = CreateFontA(15, 0, 0, 0, FW_NORMAL, FALSE, FALSE, FALSE, DEFAULT_CHARSET,
                             OUT_DEFAULT_PRECIS, CLIP_DEFAULT_PRECIS, CLEARTYPE_QUALITY,
                             FIXED_PITCH | FF_MODERN, "Consolas");
    SetBkMode(mem, TRANSPARENT);
    ShowWindow(wnd, SW_SHOW);
}

Win32Visualizer::~Win32Visualizer() {
    if (font_title_ != nullptr) {
        DeleteObject(static_cast<HGDIOBJ>(font_title_));
    }
    if (font_body_ != nullptr) {
        DeleteObject(static_cast<HGDIOBJ>(font_body_));
    }
    if (dib_bitmap_ != nullptr) {
        DeleteObject(static_cast<HGDIOBJ>(dib_bitmap_));
    }
    if (mem_dc_ != nullptr) {
        DeleteDC(static_cast<HDC>(mem_dc_));
    }
    if (hwnd_ != nullptr && IsWindow(static_cast<HWND>(hwnd_))) {
        DestroyWindow(static_cast<HWND>(hwnd_));
    }
}

void Win32Visualizer::OnKeyDown(unsigned int vk_code) noexcept {
    if (vk_code == VK_ESCAPE) {
        running_ = false;
    } else if (vk_code == '1') {
        pending_stage_ = ai::AIStage::Stage1Blind;
    } else if (vk_code == '2') {
        pending_stage_ = ai::AIStage::Stage2Greedy;
    } else if (vk_code == '3') {
        pending_stage_ = ai::AIStage::Stage3SoloGoap;
    } else if (vk_code == '4') {
        pending_stage_ = ai::AIStage::Stage4SquadGoap;
    } else if (vk_code == 'T') {
        show_threat_ = !show_threat_;
    } else if (vk_code == 'P') {
        show_paths_ = !show_paths_;
    } else if (vk_code == VK_SPACE) {
        turbo_mode_ = !turbo_mode_;
    } else if (vk_code == 'R') {
        reset_requested_ = true;
    }
}

bool Win32Visualizer::PollEvents() {
    MSG msg{};
    while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
        if (msg.message == WM_QUIT) {
            running_ = false;
        }
        TranslateMessage(&msg);
        DispatchMessageA(&msg);
    }
    return running_;
}

std::optional<ai::AIStage> Win32Visualizer::ConsumeStageSelection() noexcept {
    const auto out = pending_stage_;
    pending_stage_.reset();
    return out;
}

bool Win32Visualizer::ConsumeResetRequest() noexcept {
    const bool r = reset_requested_;
    reset_requested_ = false;
    return r;
}

void Win32Visualizer::RenderFrame(
    const sim::TacticalSimulation& sim,
    const ai::SquadController& controller,
    const SessionStats& stats) {
    if (!running_ || dib_pixels_ == nullptr) {
        return;
    }
    PaintBattlefieldScene(canvas_, sim, controller.Blackboard(), show_threat_, show_paths_);
    std::memcpy(dib_pixels_, canvas_.Data(),
                static_cast<size_t>(width_ * height_) * sizeof(uint32_t));
    RenderHudSidebar(mem_dc_, font_title_, font_body_, sim, controller, stats,
                     show_threat_, show_paths_, turbo_mode_);

    HWND wnd = static_cast<HWND>(hwnd_);
    HDC window_dc = GetDC(wnd);
    BitBlt(window_dc, 0, 0, width_, height_, static_cast<HDC>(mem_dc_), 0, 0, SRCCOPY);
    ReleaseDC(wnd, window_dc);
}

}
