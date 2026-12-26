#include "atr/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <thread>

namespace atr {

namespace {
double steady_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

WallClock::WallClock() : origin_ms_(steady_ms()) {}

double WallClock::now_ms() const { return steady_ms() - origin_ms_; }

void WallClock::wait_until(double ms) {
    const double left = ms - now_ms();
    if (left > 0) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(left));
}

RunCounts run_sequence(const std::vector<FrameInfo>& schedule, const BudgetConfig& budget,
                       const std::vector<int>& classes, double frame_overhead_ms, Tracker& tracker,
                       RunClock& clock, const RunHooks& hooks) {
    BudgetScheduler scheduler(budget);
    RunCounts counts;
    for (const auto& frame : schedule) {
        // Fetch the image first: decoding stands in for the camera and is not
        // part of the runtime's latency unless it falls behind the frame rate.
        const cv::Mat image = hooks.image ? hooks.image(frame) : cv::Mat();
        FrameLog log;
        log.frame = frame.index;
        log.arrival_ms = frame.timestamp_s * 1000.0;
        clock.wait_until(log.arrival_ms);
        log.start_ms = clock.now_ms();

        const BudgetDecision decision = scheduler.decide(log.start_ms, log.arrival_ms);
        log.detector_ran = decision.run_detector;
        log.reason = decision.reason;
        log.slack_ms = decision.slack_ms;
        log.estimate_ms = decision.estimate_ms;

        std::vector<TrackOutput> tracks;
        if (decision.run_detector) {
            FrameDetections found = hooks.detect(frame, image);
            clock.charge(found.detect_ms);
            log.detect_ms = found.detect_ms;
            scheduler.observe_detection(found.detect_ms);
            if (!classes.empty()) {
                std::erase_if(found.dets, [&](const Detection& d) {
                    return std::find(classes.begin(), classes.end(), d.class_id) == classes.end();
                });
            }
            log.num_dets = static_cast<int>(found.dets.size());
            const double t0 = steady_ms();
            tracks = tracker.update(frame, &found.dets, image.empty() ? nullptr : &image);
            log.track_ms = steady_ms() - t0;
            ++counts.detector_runs;
        } else {
            scheduler.observe_skip();
            const double t0 = steady_ms();
            tracks = tracker.update(frame, nullptr, nullptr);
            log.track_ms = steady_ms() - t0;
            ++counts.detector_skipped;
        }
        clock.charge(frame_overhead_ms);

        log.end_ms = clock.now_ms();
        log.total_ms = log.end_ms - log.start_ms;
        log.latency_ms = log.end_ms - log.arrival_ms;
        log.deadline_missed = budget.budget_ms > 0 && log.latency_ms > budget.budget_ms;
        log.num_tracks = static_cast<int>(tracks.size());
        counts.deadline_missed += log.deadline_missed;
        if (hooks.on_log) hooks.on_log(log);
        if (hooks.on_tracks) hooks.on_tracks(tracks);
    }
    return counts;
}

}  // namespace atr
