// Stereo odometry on rendered pairs: a camera moves past textured walls whose
// geometry is known, so the true pose is too.
#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <map>

#include <opencv2/imgproc.hpp>

#include "atr/stereo.hpp"

using namespace atr;

namespace {
const StereoCamera kCam{400, 320, 120, 0.5};

cv::Mat texture(int seed) {
    cv::Mat small(60, 400, CV_8U), t;
    cv::RNG rng(seed);
    rng.fill(small, cv::RNG::UNIFORM, 20, 235);
    cv::resize(small, t, {}, 8, 8, cv::INTER_CUBIC);
    return t;
}

// Corridor along z: walls at x = -4 and x = 4, floor at y = 1.5, end wall at 60.
cv::Mat render(double camera_x, double camera_z) {
    static const cv::Mat wall = texture(1), floor = texture(2), end = texture(3);
    cv::Mat out(240, 640, CV_8U);
    auto sample = [](const cv::Mat& t, double u, double v) {
        const int x = static_cast<int>(std::floor(u * 40)) % t.cols, y = static_cast<int>(std::floor(v * 40)) % t.rows;
        return t.at<uchar>((y + t.rows) % t.rows, (x + t.cols) % t.cols);
    };
    for (int v = 0; v < out.rows; ++v) {
        for (int u = 0; u < out.cols; ++u) {
            // Four rays per pixel, or far texture flickers.
            double sum = 0;
            for (int s = 0; s < 4; ++s) {
                const double dx = (u + 0.25 + 0.5 * (s % 2) - 0.5 - kCam.cx) / kCam.f;
                const double dy = (v + 0.25 + 0.5 * (s / 2) - 0.5 - kCam.cy) / kCam.f;
                const double to_wall = dx > 0 ? (4 - camera_x) / dx : dx < 0 ? (-4 - camera_x) / dx : 1e9;
                const double to_floor = dy > 0 ? 1.5 / dy : 1e9;
                const double to_end = 60 - camera_z;
                const double z = std::min({to_wall, to_floor, to_end});
                const double x = camera_x + dx * z, y = dy * z;
                if (z == to_wall) sum += sample(wall, camera_z + z + (dx > 0 ? 7 : 0), y + 5);
                else if (z == to_floor) sum += sample(floor, camera_z + z, x + 5);
                else sum += sample(end, x + 5, y + 5);
            }
            out.at<uchar>(v, u) = static_cast<uchar>(sum / 4);
        }
    }
    return out;
}

constexpr double kSpeed = 0.4;  // metres per frame, ten frames per second

std::vector<double> times(int n) {
    std::vector<double> t;
    for (int i = 0; i < n; ++i) t.push_back(i * 0.1);
    return t;
}

// Error of the distance travelled at the last frame, in metres.
double error_after(const std::vector<StereoFrame>& schedule, bool bridge, std::map<std::string, int>* sources = nullptr) {
    static std::map<int, std::pair<cv::Mat, cv::Mat>> images;
    StereoConfig config;
    config.bridge = bridge;
    StereoOdometry odometry(kCam, config);
    PoseEstimate p;
    for (const auto& f : schedule) {
        for (int i : {f.index, f.right_index}) {
            if (!images.contains(i)) images[i] = {render(0, i * kSpeed), render(kCam.baseline, i * kSpeed)};
        }
        cv::Mat left = images[f.index].first.clone(), right = images[f.right_index].second.clone();
        if (f.dark) { left.convertTo(left, -1, 0.02); right.convertTo(right, -1, 0.02); }
        p = odometry.advance(f, left, right);
        if (sources) ++(*sources)[p.source];
    }
    return std::hypot(p.pose(0, 3), p.pose(1, 3), p.pose(2, 3) - schedule.back().index * kSpeed);
}
}  // namespace

TEST_CASE("stereo faults are repeatable and leave the first frames alone") {
    StereoFaults f;
    f.drop_rate = 0.2; f.lag_rate = 0.2; f.dark_rate = 0.2; f.burst_len = 3; f.seed = 4;
    const auto a = make_stereo_schedule(times(2000), f), b = make_stereo_schedule(times(2000), f);
    REQUIRE(a.size() == b.size());
    REQUIRE(a.size() > 1500);
    REQUIRE(a.size() < 1700);
    int lag = 0, dark = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        REQUIRE(a[i].index == b[i].index);
        REQUIRE(a[i].timestamp_s == a[i].index * 0.1);
        lag += a[i].right_index == a[i].index - 1;
        dark += a[i].dark;
        if (i < 5) REQUIRE((a[i].index == static_cast<int>(i) && !a[i].dark && a[i].right_index == a[i].index));
    }
    REQUIRE(lag > 200);
    REQUIRE(dark > 200);
}

TEST_CASE("both odometries follow a clean sequence") {
    const auto clean = make_stereo_schedule(times(25), {});
    REQUIRE(error_after(clean, true) < 0.2);   // over 9.6 m
    REQUIRE(error_after(clean, false) < 0.2);
}

TEST_CASE("missing frames are bridged over the real time") {
    auto schedule = make_stereo_schedule(times(25), {});
    schedule.erase(schedule.begin() + 10, schedule.begin() + 14);
    REQUIRE(error_after(schedule, true) < 0.3);
}

TEST_CASE("dark frames are predicted, and the pose is measured again afterwards") {
    auto schedule = make_stereo_schedule(times(25), {});
    for (int i = 10; i < 14; ++i) schedule[i].dark = true;
    std::map<std::string, int> sources;
    const double bridged = error_after(schedule, true, &sources);
    REQUIRE(bridged < 0.15);
    REQUIRE(error_after(schedule, false) > 2 * bridged);
    REQUIRE(sources["predicted"] >= 4);
    REQUIRE(sources["predicted"] <= 6);
}

TEST_CASE("a right image from the frame before does not become depth") {
    auto schedule = make_stereo_schedule(times(25), {});
    for (int i = 10; i < 14; ++i) schedule[i].right_index = i - 1;
    std::map<std::string, int> sources;
    const double bridged = error_after(schedule, true, &sources);
    REQUIRE(sources["measured_old_depth"] >= 3);
    REQUIRE(bridged < 0.15);
    REQUIRE(error_after(schedule, false) > 2 * bridged);
}

TEST_CASE("after a gap too long to match, one frame is predicted and measuring goes on") {
    auto schedule = make_stereo_schedule(times(45), {});
    schedule.erase(schedule.begin() + 10, schedule.begin() + 32);  // 9 m
    std::map<std::string, int> sources;
    REQUIRE(error_after(schedule, true, &sources) < 1);
    REQUIRE(sources["predicted"] <= 2);
}
