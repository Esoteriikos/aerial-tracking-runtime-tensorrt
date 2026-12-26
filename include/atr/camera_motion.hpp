#pragma once
// How the picture moved because the camera did. Corners are followed from one
// frame to the next and a shift, turn and zoom is fitted to most of them; what
// moves differently is an object and is outvoted.
#include <vector>

#include <opencv2/core.hpp>

#include "atr/types.hpp"

namespace atr {

struct CameraMotionConfig {
    int width{640};         // frames are shrunk to this width first
    int max_corners{300};
    int min_inliers{20};    // fewer agreeing corners: assume the camera held still
};

class CameraMotion {
public:
    explicit CameraMotion(CameraMotionConfig cfg = {}) : cfg_(cfg) {}
    // View of this frame: maps its pixels to those of the first frame.
    View advance(const cv::Mat& image_bgr);
    // Corners that agreed with the last fitted motion, 0 when there was none.
    int inliers() const { return inliers_; }

private:
    CameraMotionConfig cfg_;
    cv::Mat last_;
    std::vector<cv::Point2f> corners_;
    View view_;
    int inliers_{0};
};

}  // namespace atr
