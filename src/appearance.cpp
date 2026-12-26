#include "atr/appearance.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace atr {

std::vector<float> appearance_feature(const cv::Mat& frame_bgr, const Box& b) {
    std::vector<float> f(kAppearanceBins, 0.0f);
    const int x1 = std::clamp(static_cast<int>(std::floor(b.x)), 0, frame_bgr.cols - 1);
    const int y1 = std::clamp(static_cast<int>(std::floor(b.y)), 0, frame_bgr.rows - 1);
    const int x2 = std::clamp(static_cast<int>(std::ceil(b.x2())), x1 + 1, frame_bgr.cols);
    const int y2 = std::clamp(static_cast<int>(std::ceil(b.y2())), y1 + 1, frame_bgr.rows);
    // A thousand pixels describe the colours of an object as well as all of them.
    cv::Mat crop = frame_bgr(cv::Rect(x1, y1, x2 - x1, y2 - y1)), sampled, hsv;
    const cv::Size size(std::min(crop.cols, 32), std::min(crop.rows, 32));
    if (size != crop.size()) cv::resize(crop, sampled, size, 0, 0, cv::INTER_NEAREST);
    cv::cvtColor(sampled.empty() ? crop : sampled, hsv, cv::COLOR_BGR2HSV);
    for (int y = 0; y < hsv.rows; ++y) {
        const cv::Vec3b* row = hsv.ptr<cv::Vec3b>(y);
        for (int x = 0; x < hsv.cols; ++x) {
            const int hb = std::min(15, row[x][0] * 16 / 180);
            const int sb = std::min(7, row[x][1] * 8 / 256);
            f[hb * 8 + sb] += 1.0f;
        }
    }
    double norm = 0;
    for (float v : f) norm += static_cast<double>(v) * v;
    norm = std::sqrt(norm);
    if (norm > 0) for (float& v : f) v = static_cast<float>(v / norm);
    return f;
}

float appearance_distance(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || a.empty()) return 1.0f;
    double dot = 0;
    for (size_t i = 0; i < a.size(); ++i) dot += static_cast<double>(a[i]) * b[i];
    return static_cast<float>(1.0 - std::clamp(dot, -1.0, 1.0));
}

}  // namespace atr
