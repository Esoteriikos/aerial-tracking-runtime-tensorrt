#pragma once
// Constant-velocity Kalman filter on a box parameterised as
// (cx, cy, aspect = w/h, h) with velocities, as in SORT and ByteTrack.
// Unlike those, predict() takes the real time step so that a gap of k frames
// is one prediction over k frames, not k unit predictions.
#include <opencv2/core.hpp>

#include "atr/types.hpp"

namespace atr {

class KalmanBox {
public:
    using Vec8 = cv::Matx<double, 8, 1>;
    using Mat8 = cv::Matx<double, 8, 8>;
    using Vec4 = cv::Matx<double, 4, 1>;
    using Mat4 = cv::Matx<double, 4, 4>;

    KalmanBox() = default;
    explicit KalmanBox(const Box& b);

    // Advance the state by dt frames (dt > 0).
    void predict(double dt);
    // Express the state in the pixels of a frame whose camera looks elsewhere.
    void change_view(const View& v);
    // Stop height growth while a track is lost (ByteTrack's rule).
    void zero_height_velocity() { x_(7) = 0; }
    // Fold in a measured box.
    void update(const Box& b);

    Box box() const;             // current mean as a box
    const Vec8& mean() const { return x_; }
    const Mat8& covariance() const { return P_; }
    // Squared Mahalanobis distance of a measured box to the predicted one.
    double gating_distance(const Box& b) const;

    static Vec4 to_measurement(const Box& b);

private:
    Vec8 x_{};
    Mat8 P_{};
    double std_weight_position_{1.0 / 20.0};
    double std_weight_velocity_{1.0 / 160.0};
};

}  // namespace atr
