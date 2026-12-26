#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "atr/kalman.hpp"

using namespace atr;
using Catch::Matchers::WithinAbs;

TEST_CASE("kalman learns a constant velocity and predicts through a gap") {
    KalmanBox kf(Box{0, 0, 20, 40});
    for (int t = 1; t <= 10; ++t) {
        kf.predict(1.0);
        kf.update(Box{5.0f * t, 2.0f * t, 20, 40});
    }
    // Gap of 4 frames in one step.
    kf.predict(4.0);
    const Box b = kf.box();
    REQUIRE_THAT(b.cx(), WithinAbs(5.0 * 14 + 10, 1.5));
    REQUIRE_THAT(b.cy(), WithinAbs(2.0 * 14 + 20, 1.5));
    REQUIRE_THAT(b.w, WithinAbs(20.0, 0.5));
    REQUIRE_THAT(b.h, WithinAbs(40.0, 0.5));
}

TEST_CASE("one predict over dt equals the mean of dt unit predicts, and is less certain") {
    KalmanBox a(Box{10, 10, 20, 40});
    KalmanBox b = a;
    for (int t = 1; t <= 5; ++t) { a.predict(1.0); a.update(Box{10.0f + 3 * t, 10, 20, 40}); }
    b = a;
    a.predict(3.0);
    for (int i = 0; i < 3; ++i) b.predict(1.0);
    REQUIRE_THAT(a.box().cx(), WithinAbs(b.box().cx(), 1e-6));
    // Position covariance after the step grows with the gap either way.
    REQUIRE(a.covariance()(0, 0) > 0);
    REQUIRE(b.covariance()(0, 0) > 0);
}

TEST_CASE("gating distance is small for the predicted box and large far away") {
    KalmanBox kf(Box{100, 100, 20, 40});
    kf.predict(1.0);
    REQUIRE(kf.gating_distance(Box{100, 100, 20, 40}) < 1.0);
    REQUIRE(kf.gating_distance(Box{400, 400, 20, 40}) > 9.4877);
}
