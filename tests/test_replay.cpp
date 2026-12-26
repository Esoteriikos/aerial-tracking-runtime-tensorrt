#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <string>

#include "atr/replay.hpp"

using namespace atr;

namespace {
std::vector<FrameInfo> frames(int n) {
    std::vector<FrameInfo> f(n);
    for (int i = 0; i < n; ++i) { f[i].index = i + 1; f[i].path = "f" + std::to_string(i + 1); }
    return f;
}
}  // namespace

TEST_CASE("no injection gives evenly spaced arrivals and all frames") {
    ReplayConfig c; c.fps = 10;
    auto s = make_schedule(frames(5), c);
    REQUIRE(s.size() == 5);
    REQUIRE(s[3].timestamp_s == 0.3);
    REQUIRE(s[3].index == 4);
}

TEST_CASE("drops are deterministic for a seed and keep original indices") {
    ReplayConfig c; c.drop_rate = 0.3; c.seed = 7;
    auto a = make_schedule(frames(1000), c);
    auto b = make_schedule(frames(1000), c);
    REQUIRE(a.size() == b.size());
    REQUIRE(a.size() < 800);
    REQUIRE(a.size() > 600);
    for (size_t i = 0; i < a.size(); ++i) REQUIRE(a[i].index == b[i].index);
    REQUIRE(a.front().index == 1);  // the first frame is never dropped
    c.seed = 8;
    auto d = make_schedule(frames(1000), c);
    REQUIRE(d.size() != a.size());
}

TEST_CASE("drop rate is the long-run fraction, for any burst length") {
    for (int len : {1, 4, 8}) {
        ReplayConfig c; c.drop_rate = 0.25; c.burst_len = len; c.seed = 21;
        const double kept = static_cast<double>(make_schedule(frames(40000), c).size()) / 40000;
        REQUIRE(std::abs(1 - kept - 0.25) < 0.02);
    }
}

TEST_CASE("bursts drop consecutive frames") {
    ReplayConfig c; c.drop_rate = 0.2; c.burst_len = 5; c.seed = 3;
    auto s = make_schedule(frames(2000), c);
    int max_gap = 0;
    for (size_t i = 1; i < s.size(); ++i) max_gap = std::max(max_gap, s[i].index - s[i - 1].index - 1);
    REQUIRE(max_gap >= 5);
}

TEST_CASE("jitter never reorders arrivals") {
    ReplayConfig c; c.jitter_ms = 40; c.fps = 30; c.seed = 11;
    auto s = make_schedule(frames(500), c);
    for (size_t i = 1; i < s.size(); ++i) REQUIRE(s[i].timestamp_s >= s[i - 1].timestamp_s);
}
