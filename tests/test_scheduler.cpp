#include <catch2/catch_test_macros.hpp>

#include "atr/scheduler.hpp"

using namespace atr;

TEST_CASE("unbounded budget always runs the detector") {
    BudgetScheduler s(BudgetConfig{0, 10, 0.2, 1.0});
    for (int i = 0; i < 5; ++i) {
        auto d = s.decide(1000.0 * i, 0.0);
        REQUIRE(d.run_detector);
        REQUIRE(d.reason == "unbounded");
        s.observe_detection(500.0);
    }
}

TEST_CASE("first frame runs with no estimate, then skips when the estimate does not fit") {
    BudgetScheduler s(BudgetConfig{50.0, 10, 0.2, 1.0});
    auto d0 = s.decide(0.0, 0.0);
    REQUIRE(d0.run_detector);
    REQUIRE(d0.reason == "no_estimate");
    s.observe_detection(120.0);  // way over budget

    auto d1 = s.decide(133.3, 33.3);  // arrived at 33.3, we are at 133.3: late
    REQUIRE_FALSE(d1.run_detector);
    REQUIRE(d1.reason == "late_arrival");
    s.observe_skip();

    auto d2 = s.decide(140.0, 133.3);  // slack 43.3 < 121 estimate
    REQUIRE_FALSE(d2.run_detector);
    REQUIRE(d2.reason == "estimate_exceeds_slack");
}

TEST_CASE("detector runs when the estimate fits the slack") {
    BudgetScheduler s(BudgetConfig{100.0, 10, 0.2, 1.0});
    s.decide(0, 0);
    s.observe_detection(40.0);
    auto d = s.decide(35.0, 33.3);
    REQUIRE(d.run_detector);
    REQUIRE(d.reason == "fits");
}

TEST_CASE("max_skip forces a detection even over budget") {
    BudgetScheduler s(BudgetConfig{10.0, 3, 0.2, 1.0});
    s.decide(0, 0);
    s.observe_detection(500.0);
    for (int i = 0; i < 3; ++i) {
        auto d = s.decide(600.0 + i, 0.0);
        REQUIRE_FALSE(d.run_detector);
        s.observe_skip();
    }
    auto d = s.decide(700.0, 0.0);
    REQUIRE(d.run_detector);
    REQUIRE(d.reason == "forced_max_skip");
}

TEST_CASE("estimate is an exponentially weighted mean") {
    BudgetScheduler s(BudgetConfig{100.0, 10, 0.5, 1.0});
    s.observe_detection(100.0);
    s.observe_detection(50.0);
    REQUIRE(s.estimate_ms() == 75.0);
}
