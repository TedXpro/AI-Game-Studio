/**
 * @file canvas.hpp
 * @brief Pure C++20 32-bit ARGB offscreen pixel buffer for geometric tactical rendering.
 */

#ifndef AIGAMESTUDIO_VIEW_CANVAS_HPP
#define AIGAMESTUDIO_VIEW_CANVAS_HPP

#include <cstdint>
#include <vector>

namespace squad::view {

/**
 * @brief Packs 8-bit red, green, and blue channels into 0x00RRGGBB DIB pixel format.
 *
 * @param r Red channel [0..255].
 * @param g Green channel [0..255].
 * @param b Blue channel [0..255].
 * @return Packed 32-bit pixel color.
 */
[[nodiscard]] constexpr uint32_t Rgb(uint8_t r, uint8_t g, uint8_t b) noexcept {
    return (static_cast<uint32_t>(r) << 16u) |
           (static_cast<uint32_t>(g) << 8u) |
           static_cast<uint32_t>(b);
}

/**
 * @brief Software 2D rasterizer supporting solid shapes, alpha overlays, circles, and lines.
 */
class PixelCanvas {
public:
    /**
     * @brief Allocates a 32-bit pixel framebuffer with the requested dimensions.
     *
     * @param width Framebuffer width in pixels.
     * @param height Framebuffer height in pixels.
     */
    PixelCanvas(int width, int height);

    /**
     * @brief Fills the entire framebuffer with a solid background color.
     *
     * @param color Packed 0x00RRGGBB color value.
     */
    void Clear(uint32_t color) noexcept;

    /**
     * @brief Writes a single pixel with bounds clipping.
     */
    void PutPixel(int x, int y, uint32_t color) noexcept;

    /**
     * @brief Draws a clipped axis-aligned filled rectangle.
     */
    void FillRect(int x, int y, int w, int h, uint32_t color) noexcept;

    /**
     * @brief Alpha-blends a translucent rectangle onto existing pixels.
     *
     * @param alpha Opacity in [0.0f, 1.0f].
     */
    void BlendRect(int x, int y, int w, int h, uint32_t color, float alpha) noexcept;

    /**
     * @brief Draws a 1-pixel border outline around an axis-aligned rectangle.
     */
    void DrawOutline(int x, int y, int w, int h, uint32_t color) noexcept;

    /**
     * @brief Rasterizes a filled disc centered at (cx, cy) with given pixel radius.
     */
    void FillCircle(int cx, int cy, int radius, uint32_t color) noexcept;

    /**
     * @brief Rasterizes a variable-thickness line segment between two pixel coordinates.
     */
    void DrawThickLine(int x0, int y0, int x1, int y1, int thickness, uint32_t color) noexcept;

    [[nodiscard]] int Width() const noexcept { return width_; }
    [[nodiscard]] int Height() const noexcept { return height_; }
    [[nodiscard]] const uint32_t* Data() const noexcept { return pixels_.data(); }

private:
    int width_;
    int height_;
    std::vector<uint32_t> pixels_;
};

}

#endif
