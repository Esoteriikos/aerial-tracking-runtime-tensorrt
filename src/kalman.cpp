#include "atr/kalman.hpp"

#include <algorithm>
#include <cmath>

namespace atr {

KalmanBox::Vec4 KalmanBox::to_measurement(const Box& b) {
    const double h = std::max(1e-3f, b.h);
    return Vec4(b.cx(), b.cy(), b.w / h, h);
}

KalmanBox::KalmanBox(const Box& b) {
    const Vec4 z = to_measurement(b);
    x_ = Vec8::zeros();
    for (int i = 0; i < 4; ++i) x_(i) = z(i);
    const double h = z(3);
    const double sp = 2 * std_weight_position_ * h;
    const double sv = 10 * std_weight_velocity_ * h;
    const double std[8] = {sp, sp, 1e-2, sp, sv, sv, 1e-5, sv};
    P_ = Mat8::zeros();
    for (int i = 0; i < 8; ++i) P_(i, i) = std[i] * std[i];
}

void KalmanBox::predict(double dt) {
    if (dt <= 0) return;
    Mat8 F = Mat8::eye();
    for (int i = 0; i < 4; ++i) F(i, i + 4) = dt;
    const double h = std::max(1e-3, x_(3));
    const double sp = std_weight_position_ * h;
    const double sv = std_weight_velocity_ * h;
    // Process noise grows with the step: a longer gap means less certainty.
    const double std[8] = {sp, sp, 1e-2, sp, sv, sv, 1e-5, sv};
    Mat8 Q = Mat8::zeros();
    for (int i = 0; i < 8; ++i) Q(i, i) = std[i] * std[i] * dt;
    x_ = F * x_;
    P_ = F * P_ * F.t() + Q;
}

void KalmanBox::change_view(const View& v) {
    if (v.still()) return;
    // Position and velocity turn and scale together; the height only scales and
    // the aspect ratio stays.
    Mat8 M = Mat8::eye();
    for (int k = 0; k < 8; k += 4) {
        M(k, k) = M(k + 1, k + 1) = v.a;
        M(k, k + 1) = -v.b;
        M(k + 1, k) = v.b;
        M(k + 3, k + 3) = v.zoom();
    }
    x_ = M * x_;
    x_(0) += v.tx;
    x_(1) += v.ty;
    P_ = M * P_ * M.t();
}

void KalmanBox::update(const Box& b) {
    const Vec4 z = to_measurement(b);
    const double h = std::max(1e-3, x_(3));
    const double sp = std_weight_position_ * h;
    const double std[4] = {sp, sp, 1e-1, sp};
    Mat4 R = Mat4::zeros();
    for (int i = 0; i < 4; ++i) R(i, i) = std[i] * std[i];

    cv::Matx<double, 4, 8> H = cv::Matx<double, 4, 8>::zeros();
    for (int i = 0; i < 4; ++i) H(i, i) = 1.0;

    const Mat4 S = H * P_ * H.t() + R;
    const cv::Matx<double, 8, 4> K = P_ * H.t() * S.inv();
    const Vec4 y = z - H * x_;
    x_ = x_ + K * y;
    P_ = (Mat8::eye() - K * H) * P_;
}

Box KalmanBox::box() const {
    const double h = std::max(1e-3, x_(3));
    const double w = std::max(1e-3, x_(2) * h);
    Box b;
    b.w = static_cast<float>(w);
    b.h = static_cast<float>(h);
    b.x = static_cast<float>(x_(0) - w * 0.5);
    b.y = static_cast<float>(x_(1) - h * 0.5);
    return b;
}

double KalmanBox::gating_distance(const Box& b) const {
    const double h = std::max(1e-3, x_(3));
    const double sp = std_weight_position_ * h;
    const double std[4] = {sp, sp, 1e-1, sp};
    Mat4 S = Mat4::zeros();
    for (int i = 0; i < 4; ++i) S(i, i) = P_(i, i) + std[i] * std[i];
    const Vec4 z = to_measurement(b);
    Vec4 d;
    for (int i = 0; i < 4; ++i) d(i) = z(i) - x_(i);
    double m = 0;
    for (int i = 0; i < 4; ++i) m += d(i) * d(i) / S(i, i);
    return m;
}

}  // namespace atr
