#pragma once
// Pose of a moving stereo camera from its images, and the faults to replay it
// under: frames that never arrive, a right image that is one frame old, and
// images that are dark.
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace atr {

// Rectified pair: both cameras share these, the right one is `baseline` metres
// to the right.
struct StereoCamera {
    double f{0}, cx{0}, cy{0}, baseline{0};
};

struct StereoFrame {
    int index{0};           // 0-based index in the sequence
    int right_index{0};     // which right image arrived with it
    bool dark{false};
    double timestamp_s{0};
};

struct StereoFaults {
    double drop_rate{0};    // long-run share of frames that never arrive
    double lag_rate{0};     // long-run share of frames with the previous right image
    double dark_rate{0};    // long-run share of dark frames
    int burst_len{1};       // each fault lasts this many frames
    std::uint64_t seed{1};
};

std::vector<StereoFrame> make_stereo_schedule(const std::vector<double>& times, const StereoFaults& faults);

struct StereoConfig {
    // false: plain frame-to-frame odometry. Every pose is measured against the
    // previous frame and every pair is trusted; when no pose is found, or one that
    // no car could reach, the last step is repeated.
    // true: check every frame, and bridge the ones that fail.
    bool bridge{true};
    int max_corners{600};
    int min_inliers{40};
    // Enough when the pose is also close to where the camera was expected.
    int min_inliers_expected{15};
    double min_inlier_share{0.5};
    // A pair is out of step when matched points sit this many rows apart.
    double max_row_error_px{0.6};
    double max_speed{60};  // m/s
    // Speed cannot change faster than this between two frames.
    double max_acceleration{12};  // m/s^2
};

struct PoseEstimate {
    int index{0};
    double timestamp_s{0};
    cv::Matx44d pose{cv::Matx44d::eye()};  // camera to world, world = first frame
    // "start", "measured", "measured_old_depth", "predicted"
    std::string source;
    int inliers{0};
    double row_error_px{0};
    double ms{0};
};

class StereoOdometry {
public:
    StereoOdometry(const StereoCamera& camera, const StereoConfig& config);
    ~StereoOdometry();
    PoseEstimate advance(const StereoFrame& frame, const cv::Mat& left, const cv::Mat& right);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace atr
