#pragma once
// Plain data types shared by the detector, trackers and I/O.
#include <cstdint>
#include <string>
#include <vector>

namespace atr {

struct Box {
    float x{0}, y{0}, w{0}, h{0};  // top-left corner, width, height, pixels

    float cx() const { return x + w * 0.5f; }
    float cy() const { return y + h * 0.5f; }
    float area() const { return w * h; }
    float x2() const { return x + w; }
    float y2() const { return y + h; }
};

float iou(const Box& a, const Box& b);
// Intersection over the area of `a` (used for ignored-region tests).
float ioa(const Box& a, const Box& b);

struct Detection {
    Box box;
    float score{0};
    int class_id{-1};
};

struct TrackOutput {
    int frame{0};        // 1-based frame index of the sequence
    int id{0};           // track id, stable across frames
    Box box;
    float score{0};      // last detection score
    int class_id{-1};
    bool predicted{false};  // true when no detection backed this box
};

// One frame of a sequence as the runtime sees it.
struct FrameInfo {
    int index{0};               // 1-based index in the sequence files
    double timestamp_s{0};      // arrival time in seconds from the start
    std::string path;           // image file
};

}  // namespace atr
