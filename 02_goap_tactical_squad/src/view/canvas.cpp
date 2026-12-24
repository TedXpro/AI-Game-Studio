/**
 * @file canvas.cpp
 * @brief Implementation of clipped 2D rasterization primitives on a 32-bit pixel buffer.
 */

#include "view/canvas.hpp"
#include <algorithm>
#include <cmath>

namespace squad::view {

namespace {

/**
 * @brief Linearly interpolates two packed 0x00RRGGBB colors using integer fixed-point alpha.
 */
[[nodiscard]] uint32_t LerpColor(uint32_t dst, uint32_t src, int alpha256) noexcept {
    const int inv = 256 - alpha256;
    const int r = (((dst >> 16u) & 0xFFu) * inv + ((src >> 16u) & 0xFFu) * alpha256) >> 8;
    const int g = (((dst >> 8u) & 0xFFu) * inv + ((src >> 8u) & 0xFFu) * alpha256) >> 8;
    const int b = ((dst & 0xFFu) * inv + (src & 0xFFu) * alpha256) >> 8;
    return Rgb(static_cast<uint8_t>(r), static_cast<uint8_t>(g), static_cast<uint8_t>(b));
}

}

PixelCanvas::PixelCanvas(int width, int height)
    : width_(width),
      height_(height),
      pixels_(static_cast<size_t>(width * height), 0u) {}

void PixelCanvas::Clear(uint32_t color) noexcept {
    std::fill(pixels_.begin(), pixels_.end(), color);
}

void PixelCanvas::PutPixel(int x, int y, uint32_t color) noexcept {
    if (x >= 0 && x < width_ && y >= 0 && y < height_) {
        pixels_[static_cast<size_t>(y * width_ + x)] = color;
    }
}

void PixelCanvas::FillRect(int x, int y, int w, int h, uint32_t color) noexcept {
    const int x0 = std::max(0, x);
    const int y0 = std::max(0, y);
    const int x1 = std::min(width_, x + w);
    const int y1 = std::min(height_, y + h);
    for (int py = y0; py < y1; ++py) {
        uint32_t* row = pixels_.data() + static_cast<size_t>(py * width_);
        for (int px = x0; px < x1; ++px) {
            row[px] = color;
        }
    }
}

void PixelCanvas::BlendRect(int x, int y, int w, int h, uint32_t color, float alpha) noexcept {
    const int a256 = std::clamp(static_cast<int>(alpha * 256.0f), 0, 256);
    if (a256 <= 0) {
        return;
    }
    const int x0 = std::max(0, x);
    const int y0 = std::max(0, y);
    const int x1 = std::min(width_, x + w);
    const int y1 = std::min(height_, y + h);
    for (int py = y0; py < y1; ++py) {
        uint32_t* row = pixels_.data() + static_cast<size_t>(py * width_);
        for (int px = x0; px < x1; ++px) {
            row[px] = LerpColor(row[px], color, a256);
        }
    }
}

void PixelCanvas::DrawOutline(int x, int y, int w, int h, uint32_t color) noexcept {
    if (w <= 0 || h <= 0) {
        return;
    }
    FillRect(x, y, w, 1, color);
    FillRect(x, y + h - 1, w, 1, color);
    FillRect(x, y, 1, h, color);
    FillRect(x + w - 1, y, 1, h, color);
}

void PixelCanvas::FillCircle(int cx, int cy, int radius, uint32_t color) noexcept {
    const int r2 = radius * radius;
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx * dx + dy * dy <= r2) {
                PutPixel(cx + dx, cy + dy, color);
            }
        }
    }
}

void PixelCanvas::DrawThickLine(int x0, int y0, int x1, int y1, int thickness, uint32_t color) noexcept {
    const int dx = std::abs(x1 - x0);
    const int dy = -std::abs(y1 - y0);
    const int sx = (x0 < x1) ? 1 : -1;
    const int sy = (y0 < y1) ? 1 : -1;
    int err = dx + dy;
    const int half = std::max(0, thickness / 2);

    while (true) {
        FillRect(x0 - half, y0 - half, thickness, thickness, color);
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
}

}
