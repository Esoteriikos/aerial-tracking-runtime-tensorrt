#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <set>

#include <opencv2/imgproc.hpp>

#include "atr/camera_motion.hpp"
#include "atr/tracker.hpp"

using namespace atr;

namespace {
// A large textured ground; the camera sees a window of it.
cv::Mat ground() {
    cv::Mat g(1600, 2400, CV_8UC3);
    cv::RNG rng(3);
    rng.fill(g, cv::RNG::UNIFORM, 90, 110);
    for (int i = 0; i < 1500; ++i) {
        const cv::Point p(rng.uniform(0, 2400), rng.uniform(0, 1600));
        cv::rectangle(g, p, p + cv::Point(rng.uniform(8, 40), rng.uniform(8, 40)),
                      cv::Scalar(rng.uniform(0, 255), rng.uniform(0, 255), rng.uniform(0, 255)), cv::FILLED);
    }
    return g;
}

FrameInfo at(int t) {
    FrameInfo f;
    f.index = t;
    f.timestamp_s = (t - 1) / 30.0;
    return f;
}
}  // namespace

TEST_CASE("views compose and convert between frames") {
    View turn;  // 90 degrees with a shift
    turn.a = 0; turn.b = 1; turn.tx = 5; turn.ty = 7;
    const View back = View{}.from(turn);  // from the turned frame to the identity one
    double x = 2, y = 3;
    back.apply(x, y);
    REQUIRE(std::abs(x - (0 * 2 - 1 * 3 + 5)) < 1e-9);
    REQUIRE(std::abs(y - (1 * 2 + 0 * 3 + 7)) < 1e-9);
    turn.from(View{}).apply(x, y);  // and back again
    REQUIRE(std::abs(x - 2) < 1e-9);
    REQUIRE(std::abs(y - 3) < 1e-9);
}

TEST_CASE("a panning camera is measured, with an object moving against it") {
    const cv::Mat g = ground();
    CameraMotion motion;
    View v;
    for (int t = 0; t < 10; ++t) {
        cv::Mat seen = g(cv::Rect(100 + 12 * t, 200 + 5 * t, 1280, 720)).clone();
        cv::rectangle(seen, cv::Rect(600 - 20 * t, 300, 150, 100), {0, 0, 255}, cv::FILLED);
        v = motion.advance(seen);
    }
    REQUIRE(motion.inliers() > 100);
    // Pixel (0, 0) of the last frame is (108, 45) in the first.
    double x = 0, y = 0;
    v.apply(x, y);
    REQUIRE(std::abs(x - 108) < 1.5);
    REQUIRE(std::abs(y - 45) < 1.5);
}

TEST_CASE("a picture without texture counts as a camera that held still") {
    CameraMotion motion;
    const cv::Mat flat(720, 1280, CV_8UC3, cv::Scalar(80, 80, 80));
    motion.advance(flat);
    const View v = motion.advance(flat);
    REQUIRE(motion.inliers() == 0);
    REQUIRE(v.a == 1);
    REQUIRE(v.tx == 0);
}

TEST_CASE("a track follows a camera that starts to turn between two detections") {
    // The object stands still on the ground. From frame 11 the camera moves
    // 15 px per frame, so a 20 px box is two widths away after 3 frames.
    auto follow = [](bool with_view) {
        TrackerConfig c;
        c.appearance_weight = 0;
        auto tr = make_tracker("budgeted", c);
        std::set<int> ids;
        double error = 0;
        for (int t = 1; t <= 31; ++t) {
            const float shift = 15.0f * std::max(0, t - 10);
            FrameInfo f = at(t);
            if (with_view) f.view.tx = shift;
            const std::vector<Detection> d{{{800 - shift, 300, 20, 20}, 0.9f, 0}};
            const bool detected = t <= 10 || t % 3 == 1;
            const auto out = detected ? tr->update(f, &d, nullptr) : tr->peek(f);
            for (const auto& o : out) {
                ids.insert(o.id);
                error = std::max(error, static_cast<double>(std::abs(o.box.x - (800 - shift))));
            }
        }
        return std::pair(ids.size(), error);
    };
    const auto with = follow(true), without = follow(false);
    REQUIRE(with.first == 1);
    REQUIRE(with.second < 1);
    REQUIRE(without.second > 15);
}
