#include "atr/types.hpp"

#include <algorithm>

namespace atr {

float iou(const Box& a, const Box& b) {
    const float ix1 = std::max(a.x, b.x);
    const float iy1 = std::max(a.y, b.y);
    const float ix2 = std::min(a.x2(), b.x2());
    const float iy2 = std::min(a.y2(), b.y2());
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    const float uni = a.area() + b.area() - inter;
    return uni > 0.0f ? inter / uni : 0.0f;
}

float ioa(const Box& a, const Box& b) {
    const float ix1 = std::max(a.x, b.x);
    const float iy1 = std::max(a.y, b.y);
    const float ix2 = std::min(a.x2(), b.x2());
    const float iy2 = std::min(a.y2(), b.y2());
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    return a.area() > 0.0f ? inter / a.area() : 0.0f;
}

}  // namespace atr
