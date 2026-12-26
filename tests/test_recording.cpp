// Both trackers on 50 frames of YOLOv8n output for VisDrone sequence
// uav0000305_00000_v, with the detector time set to 20 ms per frame.
#include <catch2/catch_test_macros.hpp>

#include <map>
#include <vector>

#include "atr/io.hpp"
#include "atr/pipeline.hpp"
#include "atr/replay.hpp"

using namespace atr;

namespace {
using Tracks = std::map<int, std::vector<TrackOutput>>;

Tracks run(const std::string& name, double budget_ms, bool beside = false) {
    static const Recording rec = read_recording(ATR_TEST_DATA "/uav0000305_first50.jsonl");
    std::vector<FrameInfo> frames;
    for (const auto& [index, unused] : rec) { FrameInfo f; f.index = index; frames.push_back(f); }
    ReplayConfig rc;
    BudgetConfig bc;
    bc.budget_ms = budget_ms;
    bc.max_skip = 10;
    auto tracker = make_tracker(name, TrackerConfig{});
    Tracks out;
    RunHooks hooks;
    hooks.detect = [&](const FrameInfo& f, const cv::Mat&) { return rec.at(f.index); };
    hooks.on_tracks = [&](const std::vector<TrackOutput>& t) { if (!t.empty()) out[t.front().frame] = t; };
    VirtualClock clock;
    const std::vector<int> classes{0, 3, 4, 5, 8};
    if (beside) {
        RecordedDetector worker(hooks.detect, clock);
        run_sequence_beside(make_schedule(frames, rc), bc, LateResult::AtCapture, classes, 1.0, *tracker, clock, worker, hooks);
    } else {
        run_sequence(make_schedule(frames, rc), bc, classes, 1.0, *tracker, clock, hooks);
    }
    return out;
}

// Share of the reference boxes that `t` covers (IoU >= 0.5) from frame `from` on.
double coverage(const Tracks& reference, const Tracks& t, int from) {
    int total = 0, hit = 0;
    for (const auto& [frame, boxes] : reference) {
        if (frame < from) continue;
        const auto it = t.find(frame);
        for (const auto& r : boxes) {
            ++total;
            if (it == t.end()) continue;
            for (const auto& b : it->second) if (iou(r.box, b.box) >= 0.5f) { ++hit; break; }
        }
    }
    return static_cast<double>(hit) / total;
}
}  // namespace

TEST_CASE("at full rate both trackers follow the same objects") {
    const auto ours = run("budgeted", 0), byte = run("bytetrack", 0);
    REQUIRE(coverage(byte, ours, 3) > 0.9);
    REQUIRE(coverage(ours, byte, 3) > 0.9);
}

TEST_CASE("when the detector does not fit the budget the budgeted tracker keeps covering objects") {
    const auto reference = run("bytetrack", 0);
    const double ours = coverage(reference, run("budgeted", 16), 24);
    const double byte = coverage(reference, run("bytetrack", 16), 24);
    REQUIRE(ours > 0.5);
    REQUIRE(byte < 0.2);
}

TEST_CASE("beside the loop the same detector keeps nearly everything within the same budget") {
    const auto reference = run("bytetrack", 0);
    const double beside = coverage(reference, run("budgeted", 16, true), 4);
    REQUIRE(beside > 0.85);
    REQUIRE(beside > coverage(reference, run("budgeted", 16), 4) + 0.2);
}
