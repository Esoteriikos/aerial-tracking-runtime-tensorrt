#pragma once
// A cheap appearance descriptor: an L2-normalised HSV colour histogram of the
// box crop. No learned re-identification network: that would not fit the CPU
// budget this project is about, and small drone objects give it little to
// work with anyway. The tracker treats this as a weak tie-breaker.
#include <vector>

#include <opencv2/core.hpp>

#include "atr/types.hpp"

namespace atr {

constexpr int kAppearanceBins = 16 * 8;  // H x S

std::vector<float> appearance_feature(const cv::Mat& frame_bgr, const Box& b);
// 1 - cosine similarity, in [0, 2]; 0 for identical histograms.
float appearance_distance(const std::vector<float>& a, const std::vector<float>& b);

}  // namespace atr
