#include "atr/stereo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace atr {

namespace {

// Bursts of `len` frames that cover `rate` of a sequence in the long run.
std::vector<char> bursts(size_t n, double rate, int len, std::mt19937_64& rng) {
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::vector<char> hit(n, 0);
    const double l = std::max(1, len);
    const double start = rate > 0 ? rate / (l * (1.0 - rate) + rate) : 0.0;
    int left = 0;
    // The first frames stay clean: a sequence has to begin somewhere.
    for (size_t i = 5; i < n; ++i) {
        if (left > 0) { hit[i] = 1; --left; }
        else if (start > 0 && uni(rng) < start) { hit[i] = 1; left = len - 1; }
    }
    return hit;
}

cv::Matx44d rigid(const cv::Mat& rvec, const cv::Mat& tvec) {
    cv::Mat r;
    cv::Rodrigues(rvec, r);
    cv::Matx44d t = cv::Matx44d::eye();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) t(i, j) = r.at<double>(i, j);
        t(i, 3) = tvec.at<double>(i);
    }
    return t;
}

cv::Matx44d inverse(const cv::Matx44d& t) {
    cv::Matx44d r = cv::Matx44d::eye();
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            r(i, j) = t(j, i);
            r(i, 3) -= t(j, i) * t(j, 3);
        }
    }
    return r;
}

void to_vectors(const cv::Matx44d& t, cv::Mat& rvec, cv::Mat& tvec) {
    cv::Mat r(3, 3, CV_64F);
    tvec = cv::Mat(3, 1, CV_64F);
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) r.at<double>(i, j) = t(i, j);
        tvec.at<double>(i) = t(i, 3);
    }
    cv::Rodrigues(r, rvec);
}

double length(const cv::Matx44d& t) { return std::hypot(t(0, 3), t(1, 3), t(2, 3)); }

// The same motion continued for `k` times as long.
cv::Matx44d scaled(const cv::Matx44d& t, double k) {
    cv::Mat rvec, tvec;
    to_vectors(t, rvec, tvec);
    return rigid(rvec * k, tvec * k);
}

// Points followed from one image to another and back again.
void follow(const cv::Mat& from, const cv::Mat& to, const std::vector<cv::Point2f>& points,
            std::vector<cv::Point2f>& moved, std::vector<uchar>& good, bool have_guess) {
    good.assign(points.size(), 0);
    if (points.empty()) { moved.clear(); return; }
    std::vector<cv::Point2f> back = points;
    std::vector<uchar> there, home;
    std::vector<float> error;
    if (!have_guess) moved = points;
    const cv::TermCriteria stop(cv::TermCriteria::COUNT | cv::TermCriteria::EPS, 30, 0.01);
    cv::calcOpticalFlowPyrLK(from, to, points, moved, there, error, {21, 21}, 3, stop, cv::OPTFLOW_USE_INITIAL_FLOW);
    cv::calcOpticalFlowPyrLK(to, from, moved, back, home, error, {21, 21}, 3, stop, cv::OPTFLOW_USE_INITIAL_FLOW);
    const cv::Rect2f inside(0, 0, static_cast<float>(to.cols), static_cast<float>(to.rows));
    for (size_t i = 0; i < points.size(); ++i) {
        const cv::Point2f d = back[i] - points[i];
        good[i] = there[i] && home[i] && inside.contains(moved[i]) && std::hypot(d.x, d.y) < 1.0f;
    }
}

}  // namespace

std::vector<StereoFrame> make_stereo_schedule(const std::vector<double>& times, const StereoFaults& faults) {
    std::mt19937_64 rng(faults.seed);
    const auto dropped = bursts(times.size(), faults.drop_rate, faults.burst_len, rng);
    const auto lagging = bursts(times.size(), faults.lag_rate, faults.burst_len, rng);
    const auto dark = bursts(times.size(), faults.dark_rate, faults.burst_len, rng);
    std::vector<StereoFrame> out;
    for (size_t i = 0; i < times.size(); ++i) {
        if (dropped[i]) continue;
        const int index = static_cast<int>(i);
        out.push_back({index, lagging[i] ? index - 1 : index, dark[i] != 0, times[i]});
    }
    return out;
}

struct StereoOdometry::Impl {
    StereoCamera cam;
    StereoConfig cfg;
    cv::Matx33d k;

    // The frame poses are measured against, with the depth of its corners.
    cv::Mat ref_image;
    std::vector<cv::Point2f> ref_pixels;
    std::vector<cv::Point3f> ref_points;
    cv::Matx44d ref_pose{cv::Matx44d::eye()};

    cv::Matx44d pose{cv::Matx44d::eye()};
    double time{0};
    // Last measured motion and the time it took; carried on when nothing better
    // is known.
    cv::Matx44d step{cv::Matx44d::eye()};
    double step_s{0};
    bool started{false};
    int blind{0};  // frames in a row without a measured pose

    Impl(const StereoCamera& c, const StereoConfig& config)
        : cam(c), cfg(config), k(c.f, 0, c.cx, 0, c.f, c.cy, 0, 0, 1) {}

    struct Depth {
        std::vector<cv::Point2f> pixels;
        std::vector<cv::Point3f> points;
        double row_error{0};
    };

    Depth measure_depth(const cv::Mat& left, const cv::Mat& right) const {
        Depth out;
        std::vector<cv::Point2f> corners, other;
        cv::goodFeaturesToTrack(left, corners, cfg.max_corners, 0.005, 10);
        std::vector<uchar> good;
        follow(left, right, corners, other, good, false);
        std::vector<double> rows;
        for (size_t i = 0; i < corners.size(); ++i) {
            if (!good[i]) continue;
            const double disparity = corners[i].x - other[i].x;
            const double row = std::abs(corners[i].y - other[i].y);
            if (row < 8) rows.push_back(row);
            if (row > 1.5 || disparity < 1.5) continue;
            const double z = cam.f * cam.baseline / disparity;
            out.pixels.push_back(corners[i]);
            out.points.emplace_back(static_cast<float>((corners[i].x - cam.cx) * z / cam.f),
                                    static_cast<float>((corners[i].y - cam.cy) * z / cam.f), static_cast<float>(z));
        }
        if (rows.empty()) { out.row_error = 99; return out; }
        std::nth_element(rows.begin(), rows.begin() + rows.size() / 2, rows.end());
        out.row_error = rows[rows.size() / 2];
        return out;
    }

    void set_reference(const cv::Mat& left, Depth depth) {
        ref_image = left.clone();
        ref_pixels = std::move(depth.pixels);
        ref_points = std::move(depth.points);
        ref_pose = pose;
    }

    // Motion from the reference to this image, starting from a guess.
    std::optional<cv::Matx44d> measure_motion(const cv::Mat& left, const cv::Matx44d& guess, bool use_guess,
                                              int& inliers, double& share) const {
        inliers = 0;
        share = 0;
        if (ref_points.size() < 6) return std::nullopt;
        cv::Mat rvec, tvec;
        to_vectors(inverse(guess), rvec, tvec);
        std::vector<cv::Point2f> moved;
        if (use_guess) cv::projectPoints(ref_points, rvec, tvec, k, cv::noArray(), moved);
        std::vector<uchar> good;
        follow(ref_image, left, ref_pixels, moved, good, use_guess);
        std::vector<cv::Point3f> points;
        std::vector<cv::Point2f> pixels;
        for (size_t i = 0; i < good.size(); ++i) {
            if (good[i]) { points.push_back(ref_points[i]); pixels.push_back(moved[i]); }
        }
        if (points.size() < 6) return std::nullopt;
        std::vector<int> agree;
        if (!cv::solvePnPRansac(points, pixels, k, cv::noArray(), rvec, tvec, use_guess, 200, 1.5f, 0.999, agree,
                                cv::SOLVEPNP_ITERATIVE)) {
            return std::nullopt;
        }
        inliers = static_cast<int>(agree.size());
        share = static_cast<double>(inliers) / static_cast<double>(points.size());
        if (inliers < 6) return std::nullopt;
        std::vector<cv::Point3f> p;
        std::vector<cv::Point2f> q;
        for (int i : agree) { p.push_back(points[i]); q.push_back(pixels[i]); }
        cv::solvePnPRefineLM(p, q, k, cv::noArray(), rvec, tvec);
        return inverse(rigid(rvec, tvec));  // this frame in the reference's coordinates
    }

    // Frame to frame, everything trusted.
    void plain(const cv::Mat& left, const cv::Mat& right, double dt, PoseEstimate& out) {
        double share = 0;
        const auto motion = measure_motion(left, cv::Matx44d::eye(), false, out.inliers, share);
        if (motion && length(*motion) <= cfg.max_speed * dt) {
            step = *motion;
            out.source = "measured";
        } else {
            out.source = "predicted";
        }
        pose = pose * step;
        Depth depth = measure_depth(left, right);
        out.row_error_px = depth.row_error;
        set_reference(left, std::move(depth));
    }

    void bridged(const cv::Mat& left, const cv::Mat& right, double dt, PoseEstimate& out) {
        // Where the camera would be if it just carried on for the real time.
        const cv::Matx44d carried = step_s > 0 ? scaled(step, dt / step_s) : cv::Matx44d::eye();
        const cv::Matx44d expected = pose * carried;
        double share = 0;
        const auto motion = measure_motion(left, inverse(ref_pose) * expected, step_s > 0, out.inliers, share);
        bool sound = motion && out.inliers >= cfg.min_inliers_expected && share >= cfg.min_inlier_share;
        cv::Matx44d next = expected;
        if (sound) {
            next = ref_pose * *motion;
            // The longer the camera was blind, the more its speed may have changed.
            const double surprise = length(inverse(expected) * next);
            const double span = dt * (1 + blind);
            const double allowed = cfg.max_acceleration * span * span + 0.05 * length(carried) + 0.1;
            // Few matches have to agree better with what was expected, and that
            // does not loosen with the length of the gap.
            const bool few = out.inliers < cfg.min_inliers;
            if (few) sound = step_s > 0 && surprise <= std::min(allowed, 0.1 * length(carried) + 0.1);
            else if (step_s > 0 && surprise > allowed) sound = false;
        }
        if (sound) {
            const cv::Matx44d taken = inverse(pose) * next;
            // After blind frames the step also repairs their error, so it says
            // little about speed.
            if (blind == 0) { step = taken; step_s = dt; }
            pose = next;
            blind = 0;
        } else {
            pose = expected;
            ++blind;
        }
        Depth depth = measure_depth(left, right);
        out.row_error_px = depth.row_error;
        const bool pair_in_step = depth.row_error <= cfg.max_row_error_px &&
                                  static_cast<int>(depth.points.size()) >= cfg.min_inliers;
        out.source = !sound ? "predicted" : pair_in_step ? "measured" : "measured_old_depth";
        // Keep the old reference while this pair cannot be trusted. A sound pair
        // takes its place even when its own pose had to be predicted: the next
        // frames see it better than one that is further back.
        if (pair_in_step) set_reference(left, std::move(depth));
    }
};

StereoOdometry::StereoOdometry(const StereoCamera& camera, const StereoConfig& config)
    : impl_(std::make_unique<Impl>(camera, config)) {}
StereoOdometry::~StereoOdometry() = default;

PoseEstimate StereoOdometry::advance(const StereoFrame& frame, const cv::Mat& left, const cv::Mat& right) {
    const auto t0 = std::chrono::steady_clock::now();
    Impl& s = *impl_;
    PoseEstimate out;
    out.index = frame.index;
    out.timestamp_s = frame.timestamp_s;
    if (!s.started) {
        auto depth = s.measure_depth(left, right);
        out.row_error_px = depth.row_error;
        s.set_reference(left, std::move(depth));
        s.started = true;
        out.source = "start";
    } else if (s.cfg.bridge) {
        s.bridged(left, right, frame.timestamp_s - s.time, out);
    } else {
        s.plain(left, right, frame.timestamp_s - s.time, out);
    }
    s.time = frame.timestamp_s;
    out.pose = s.pose;
    out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

}  // namespace atr
