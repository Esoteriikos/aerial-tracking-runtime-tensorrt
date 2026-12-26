#pragma once
// Plain data types shared by the detector, trackers and I/O.
#include <cmath>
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

// Where the camera looks: a turn, zoom and shift that maps pixels of a frame to
// a common reference, x' = a x - b y + tx, y' = b x + a y + ty.
struct View {
    double a{1}, b{0}, tx{0}, ty{0};

    void apply(double& x, double& y) const {
        const double u = a * x - b * y + tx, v = b * x + a * y + ty;
        x = u;
        y = v;
    }
    double zoom() const { return std::hypot(a, b); }
    bool still() const { return a == 1 && b == 0 && tx == 0 && ty == 0; }
    // Apply `first`, then this.
    View after(const View& first) const {
        View r{a * first.a - b * first.b, b * first.a + a * first.b, first.tx, first.ty};
        apply(r.tx, r.ty);
        return r;
    }
    View inverse() const {
        const double n = a * a + b * b;
        View r{a / n, -b / n, 0, 0};
        double x = -tx, y = -ty;
        r.apply(x, y);
        r.tx = x;
        r.ty = y;
        return r;
    }
    // Pixels of a frame with view `other` to pixels of a frame with this view.
    View from(const View& other) const { return inverse().after(other); }
};

// One frame of a sequence as the runtime sees it.
struct FrameInfo {
    int index{0};               // 1-based index in the sequence files
    double timestamp_s{0};      // arrival time in seconds from the start
    std::string path;           // image file
    View view;                  // identity when camera motion is not measured
};

}  // namespace atr
