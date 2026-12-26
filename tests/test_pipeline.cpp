#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <vector>

#include "atr/pipeline.hpp"
#include "atr/replay.hpp"

using namespace atr;

namespace {
struct Result {
    RunCounts counts;
    std::vector<FrameLog> logs;
    std::vector<TrackOutput> tracks;
};

// One object crossing the image; every detection costs `detect_ms`.
Result run(double budget_ms, double detect_ms, int max_skip = 10, int n = 60) {
    std::vector<FrameInfo> frames(n);
    for (int i = 0; i < n; ++i) frames[i].index = i + 1;
    const auto schedule = make_schedule(frames, ReplayConfig{});
    auto tracker = make_tracker("budgeted", TrackerConfig{});
    Result r;
    RunHooks hooks;
    hooks.detect = [&](const FrameInfo& f, const cv::Mat&) {
        const Box b{10.0f + 3 * f.index, 50, 40, 30};
        return FrameDetections{{{b, 0.9f, 3}, {b, 0.8f, 1}}, detect_ms};
    };
    hooks.on_log = [&](const FrameLog& l) { r.logs.push_back(l); };
    hooks.on_tracks = [&](const std::vector<TrackOutput>& t) { r.tracks.insert(r.tracks.end(), t.begin(), t.end()); };
    BudgetConfig b;
    b.budget_ms = budget_ms;
    b.max_skip = max_skip;
    VirtualClock clock;
    r.counts = run_sequence(schedule, b, {3}, 1.0, *tracker, clock, hooks);
    return r;
}
}  // namespace

TEST_CASE("without a budget a slow detector runs on every frame and latency grows") {
    const auto r = run(0, 50);  // frames arrive every 33.3 ms
    REQUIRE(r.counts.detector_runs == 60);
    REQUIRE(r.counts.detector_skipped == 0);
    REQUIRE(r.logs.back().latency_ms > 900);
}

TEST_CASE("a budget that fits the detector never skips") {
    const auto r = run(30, 20);
    REQUIRE(r.counts.detector_skipped == 0);
    REQUIRE(r.counts.deadline_missed == 0);
}

TEST_CASE("a tight budget bounds latency and keeps the one identity") {
    const auto r = run(30, 50);
    REQUIRE(r.counts.detector_skipped > 0);
    REQUIRE(r.counts.detector_runs > 1);
    double worst = 0;
    for (const auto& l : r.logs) worst = std::max(worst, l.latency_ms);
    REQUIRE(worst < 60);
    REQUIRE(r.tracks.size() > 40);
    for (const auto& t : r.tracks) REQUIRE(t.id == r.tracks.front().id);
}

TEST_CASE("the default skip limit keeps p95 latency inside the budget") {
    const auto r = run(16, 25, BudgetConfig{}.max_skip, 1000);
    std::vector<double> latency;
    for (const auto& l : r.logs) latency.push_back(l.latency_ms);
    std::sort(latency.begin(), latency.end());
    REQUIRE(latency[950] < 16);
    REQUIRE(latency.back() > 16);  // the forced detections do miss
}

TEST_CASE("classes that are not tracked are removed before association") {
    for (const auto& l : run(0, 5).logs) REQUIRE(l.num_dets == 1);
}

TEST_CASE("the virtual clock makes runs repeatable") {
    const auto a = run(30, 50), b = run(30, 50);
    REQUIRE(a.logs.size() == b.logs.size());
    for (size_t i = 0; i < a.logs.size(); ++i) {
        REQUIRE(a.logs[i].reason == b.logs[i].reason);
        REQUIRE(a.logs[i].latency_ms == b.logs[i].latency_ms);
    }
}
