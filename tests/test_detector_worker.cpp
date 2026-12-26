// The detector beside the frame loop: timing on the virtual clock, the thread,
// and what a late result does to the tracks.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <set>
#include <stdexcept>
#include <thread>

#include "atr/pipeline.hpp"
#include "atr/replay.hpp"

using namespace atr;

namespace {
FrameInfo frame_at(int index, double fps = 30) {
    FrameInfo f;
    f.index = index;
    f.timestamp_s = (index - 1) / fps;
    return f;
}

float true_x(int index) { return 10.0f + 6 * index; }

FrameDetections object_at(int index, double detect_ms) {
    return {{{{true_x(index), 50, 40, 30}, 0.9f, 3}}, detect_ms};
}

struct Result {
    RunCounts counts;
    std::vector<FrameLog> logs;
    std::vector<TrackOutput> tracks;

    double worst_latency() const {
        double w = 0;
        for (const auto& l : logs) w = std::max(w, l.latency_ms);
        return w;
    }
    // Mean distance to the true position once the track has settled.
    double error() const {
        double sum = 0;
        int n = 0;
        for (const auto& t : tracks) if (t.frame > 20) { sum += std::abs(t.box.x - true_x(t.frame)); ++n; }
        return sum / n;
    }
};

Result run(double budget_ms, double detect_ms, LateResult late, const std::string& name = "budgeted", int n = 90,
           double fps = 30, double overhead_ms = 1) {
    std::vector<FrameInfo> frames(n);
    for (int i = 0; i < n; ++i) frames[i].index = i + 1;
    auto tracker = make_tracker(name, TrackerConfig{});
    Result r;
    RunHooks hooks;
    hooks.on_log = [&](const FrameLog& l) { r.logs.push_back(l); };
    hooks.on_tracks = [&](const std::vector<TrackOutput>& t) { r.tracks.insert(r.tracks.end(), t.begin(), t.end()); };
    BudgetConfig b;
    b.budget_ms = budget_ms;
    b.overhead_ms = overhead_ms;
    ReplayConfig rc;
    rc.fps = fps;
    VirtualClock clock;
    RecordedDetector worker([&](const FrameInfo& f, const cv::Mat&) { return object_at(f.index, detect_ms); }, clock);
    r.counts = run_sequence_beside(make_schedule(frames, rc), b, late, {3}, overhead_ms, *tracker, clock, worker, hooks);
    return r;
}
}  // namespace

TEST_CASE("a recorded detection is ready after its recorded time") {
    VirtualClock clock;
    RecordedDetector worker([](const FrameInfo& f, const cv::Mat&) { return object_at(f.index, 40); }, clock);
    worker.offer({frame_at(1), {}});
    worker.wait(1, 16);
    REQUIRE(clock.now_ms() == 16);
    REQUIRE(worker.take().empty());
    REQUIRE(worker.busy_since_ms() == 0);

    // Frames 2 and 3 arrive while frame 1 is in the detector: 3 replaces 2.
    clock.wait_until(20);
    worker.offer({frame_at(2), {}});
    clock.wait_until(30);
    worker.offer({frame_at(3), {}});
    worker.wait(3, 1000);
    REQUIRE(clock.now_ms() == 80);
    const auto done = worker.take();
    REQUIRE(done.size() == 2);
    REQUIRE(done[0].frame.index == 1);
    REQUIRE(done[1].frame.index == 3);
    REQUIRE_FALSE(worker.busy_since_ms());
}

TEST_CASE("a detector slower than the budget costs no deadline and still sees every frame") {
    const auto r = run(16, 25, LateResult::AtCapture);  // frames every 33.3 ms
    REQUIRE(r.counts.deadline_missed == 0);
    REQUIRE(r.worst_latency() <= 16);
    REQUIRE(r.counts.detector_runs >= 88);
    std::set<int> ids;
    for (const auto& t : r.tracks) ids.insert(t.id);
    REQUIRE(ids.size() == 1);
    REQUIRE(r.tracks.size() >= 85);
}

TEST_CASE("a detector slower than the frame rate works on the newest frame it can get") {
    const auto r = run(16, 50, LateResult::AtCapture);
    REQUIRE(r.counts.deadline_missed == 0);
    // 90 frames last 3 s, enough for 60 detections of 50 ms.
    REQUIRE(r.counts.detector_runs >= 55);
    for (const auto& l : r.logs) if (l.detector_ran) REQUIRE(l.frame - l.detection_frame <= 3);
}

TEST_CASE("a detection that fits the budget is used on its own frame") {
    const auto r = run(16, 10, LateResult::AtCapture);
    REQUIRE(r.counts.deadline_missed == 0);
    for (const auto& l : r.logs) {
        REQUIRE(l.detection_frame == l.frame);
        REQUIRE(l.latency_ms < 12);
    }
}

TEST_CASE("a late result belongs to the frame the detector saw") {
    // The object moves 6 px per frame; 50 ms detections are two frames old.
    REQUIRE(run(16, 50, LateResult::AtCapture).error() < 1);
    REQUIRE(run(16, 50, LateResult::AsCurrent).error() > 8);
    REQUIRE(run(16, 50, LateResult::AtCapture, "bytetrack").error() > 8);  // its last answer stands
}

TEST_CASE("peek predicts without changing the tracker") {
    auto a = make_tracker("budgeted", TrackerConfig{}), b = make_tracker("budgeted", TrackerConfig{});
    for (int t = 1; t <= 10; ++t) {
        const auto d = object_at(t, 0).dets;
        a->update(frame_at(t), &d, nullptr);
        b->update(frame_at(t), &d, nullptr);
        const auto ahead = a->peek(frame_at(t + 3));
        if (t == 10) {
            REQUIRE(ahead.size() == 1);
            REQUIRE(ahead[0].predicted);
            REQUIRE(ahead[0].frame == 13);
            REQUIRE(std::abs(ahead[0].box.x - true_x(13)) < 3);  // it moved 18 px
        }
    }
    const auto d = object_at(11, 0).dets;
    const auto x = a->update(frame_at(11), &d, nullptr), y = b->update(frame_at(11), &d, nullptr);
    REQUIRE(x.size() == y.size());
    REQUIRE(x[0].box.x == y[0].box.x);
}

TEST_CASE("the detector thread answers, keeps only the newest waiting frame and stops cleanly") {
    using namespace std::chrono_literals;
    WallClock clock;
    ThreadedDetector worker([](const FrameInfo& f, const cv::Mat&) {
        std::this_thread::sleep_for(60ms);
        return object_at(f.index, 60);
    }, clock);
    worker.offer({frame_at(1), {}});
    while (!worker.busy_since_ms()) std::this_thread::yield();
    worker.offer({frame_at(2), {}});
    worker.offer({frame_at(3), {}});
    worker.wait(1, clock.now_ms() + 5);
    worker.wait(3, clock.now_ms() + 5000);
    const auto done = worker.take();
    REQUIRE(done.size() == 2);
    REQUIRE(done[0].frame.index == 1);
    REQUIRE(done[1].frame.index == 3);
    worker.offer({frame_at(4), {}});  // still under way when the worker is destroyed
}

TEST_CASE("an error in the detector thread reaches the frame loop") {
    WallClock clock;
    ThreadedDetector worker([](const FrameInfo&, const cv::Mat&) -> FrameDetections {
        throw std::runtime_error("inference failed");
    }, clock);
    worker.offer({frame_at(1), {}});
    worker.wait(1, clock.now_ms() + 5000);
    REQUIRE_THROWS_AS(worker.take(), std::runtime_error);
}

TEST_CASE("the detector cannot run beside the loop without a budget") {
    REQUIRE_THROWS(run(0, 10, LateResult::AtCapture));
}

TEST_CASE("frames that arrive faster than they can be answered are shed, not queued") {
    // 500 frames per second and 5 ms of work each: at most two in five fit.
    const auto r = run(16, 25, LateResult::AtCapture, "budgeted", 1000, 500, 5);
    REQUIRE(r.counts.shed > 500);
    REQUIRE(r.counts.shed < 700);
    REQUIRE(r.logs.size() == 1000);
    int late = 0;
    for (const auto& l : r.logs) if (!l.shed && l.latency_ms > 16) ++late;
    REQUIRE(late == r.counts.deadline_missed);
    REQUIRE(late == 0);
    std::set<int> shed, answered;
    for (const auto& l : r.logs) if (l.shed) shed.insert(l.frame);
    for (const auto& t : r.tracks) answered.insert(t.frame);
    for (int f : answered) REQUIRE_FALSE(shed.contains(f));
}

TEST_CASE("nothing is shed while the loop keeps up") {
    REQUIRE(run(16, 25, LateResult::AtCapture).counts.shed == 0);
    REQUIRE(run(16, 25, LateResult::AtCapture, "budgeted", 1000, 500, 1).counts.shed == 0);
}

TEST_CASE("a frame is not given up when nothing waits behind it") {
    // 20 ms of work for a 16 ms budget and a frame every 50 ms: every answer is
    // late, none is withheld.
    const auto r = run(16, 25, LateResult::AtCapture, "budgeted", 60, 20, 20);
    REQUIRE(r.counts.shed == 0);
    REQUIRE(r.counts.deadline_missed == 60);
}
