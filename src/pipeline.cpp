#include "atr/pipeline.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>
#include <stdexcept>
#include <thread>

namespace atr {

namespace {
double steady_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void keep_classes(FrameDetections& found, const std::vector<int>& classes) {
    if (classes.empty()) return;
    std::erase_if(found.dets, [&](const Detection& d) {
        return std::find(classes.begin(), classes.end(), d.class_id) == classes.end();
    });
}

void follow_camera(FrameInfo& frame, const cv::Mat& image, const RunHooks& hooks, FrameLog& log) {
    if (!hooks.view) return;
    const double t0 = steady_ms();
    frame.view = hooks.view(frame, image);
    log.camera_ms = steady_ms() - t0;
}

// What a step of the loop costs: the running mean plus twice the mean deviation,
// so that an ordinary slow frame still fits.
class CostEstimate {
public:
    CostEstimate(double first_ms, double alpha) : mean_(first_ms), alpha_(alpha) {}
    void observe(double ms) {
        deviation_ += alpha_ * (std::abs(ms - mean_) - deviation_);
        mean_ += alpha_ * (ms - mean_);
    }
    double ms() const { return mean_ + 2 * deviation_; }

private:
    double mean_, alpha_, deviation_{0};
};

void finish_frame(FrameLog& log, const RunClock& clock, const BudgetConfig& budget,
                  const std::vector<TrackOutput>& tracks, const RunHooks& hooks, RunCounts& counts) {
    log.end_ms = clock.now_ms();
    log.total_ms = log.end_ms - log.start_ms;
    log.latency_ms = log.end_ms - log.arrival_ms;
    log.deadline_missed = budget.budget_ms > 0 && log.latency_ms > budget.budget_ms;
    log.num_tracks = static_cast<int>(tracks.size());
    counts.deadline_missed += log.deadline_missed;
    if (hooks.on_tracks) hooks.on_tracks(tracks);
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
    for (FrameInfo frame : schedule) {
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

        follow_camera(frame, image, hooks, log);
        std::vector<TrackOutput> tracks;
        if (decision.run_detector) {
            FrameDetections found = hooks.detect(frame, image);
            clock.charge(found.detect_ms);
            log.detect_ms = found.detect_ms;
            scheduler.observe_detection(found.detect_ms);
            keep_classes(found, classes);
            log.detections = 1;
            log.detection_frame = frame.index;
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

        finish_frame(log, clock, budget, tracks, hooks, counts);
        if (hooks.on_log) hooks.on_log(log);
    }
    return counts;
}

RunCounts run_sequence_beside(const std::vector<FrameInfo>& schedule, const BudgetConfig& budget, LateResult late,
                              const std::vector<int>& classes, double frame_overhead_ms, Tracker& tracker,
                              RunClock& clock, DetectorWorker& worker, const RunHooks& hooks) {
    if (budget.budget_ms <= 0) throw std::invalid_argument("a detector beside the loop needs a budget");
    BudgetScheduler timing(budget);  // used for its running mean of detector times
    CostEstimate predict(budget.overhead_ms, budget.ewma_alpha), update(budget.overhead_ms, budget.ewma_alpha);
    std::map<int, View> views;  // of frames the detector may still answer for
    RunCounts counts;
    for (FrameInfo frame : schedule) {
        const cv::Mat image = hooks.image ? hooks.image(frame) : cv::Mat();
        FrameLog log;
        log.frame = frame.index;
        log.arrival_ms = frame.timestamp_s * 1000.0;
        clock.wait_until(log.arrival_ms);
        log.start_ms = clock.now_ms();
        const double deadline = log.arrival_ms + budget.budget_ms;
        log.slack_ms = deadline - log.start_ms;
        log.estimate_ms = timing.estimate_ms();
        // A frame that comes straight in is always tried: giving it up helps no one.
        const bool waited = log.slack_ms < 0.9 * budget.budget_ms;
        if (waited && log.slack_ms < predict.ms()) {
            log.reason = "shed";
            log.shed = true;
            log.end_ms = log.start_ms;
            log.latency_ms = log.end_ms - log.arrival_ms;
            ++counts.shed;
            if (hooks.on_log) hooks.on_log(log);
            continue;
        }

        // A detection under way has to end before this frame's can start.
        const auto busy_since = worker.busy_since_ms();
        worker.offer({frame, image});
        double begins = log.start_ms;
        if (busy_since) begins = std::max(begins, *busy_since + log.estimate_ms);
        if (log.estimate_ms < 0) log.reason = "no_estimate";
        else if (begins + log.estimate_ms + update.ms() > deadline) log.reason = "estimate_exceeds_slack";
        else log.reason = "fits";
        // The detector is busy with this frame meanwhile.
        const double camera_from = clock.now_ms();
        follow_camera(frame, image, hooks, log);
        const double camera_ms = clock.now_ms() - camera_from;
        views[frame.index] = frame.view;
        if (log.reason != "estimate_exceeds_slack") worker.wait(frame.index, deadline - update.ms());

        std::vector<TrackOutput> tracks;
        auto results = worker.take();
        auto work_in = [&] {
            const double from = clock.now_ms();
            for (auto& r : results) {
                timing.observe_detection(r.found.detect_ms);
                keep_classes(r.found, classes);
                log.detector_ran = true;
                log.detect_ms = r.found.detect_ms;
                log.num_dets = static_cast<int>(r.found.dets.size());
                log.detection_frame = r.frame.index;
                ++log.detections;
                // The frame was handed over before its view was known.
                r.frame.view = views.at(r.frame.index);
                views.erase(views.begin(), views.lower_bound(r.frame.index));
                const double t0 = steady_ms();
                tracks = tracker.update(late == LateResult::AtCapture ? r.frame : frame, &r.found.dets,
                                        r.image.empty() ? nullptr : &r.image);
                log.track_ms += steady_ms() - t0;
                clock.charge(frame_overhead_ms);
            }
            if (!results.empty()) update.observe((clock.now_ms() - from) / static_cast<double>(results.size()));
        };
        // Results come first when there is time for them. When there is not, the
        // frame is answered from the tracks as they are.
        const bool answer_first = deadline - clock.now_ms() < update.ms() * static_cast<double>(results.size());
        if (!answer_first) work_in();
        const double predict_from = clock.now_ms();
        if (log.detection_frame != frame.index && !(log.detector_ran && late == LateResult::AsCurrent)) {
            const double t0 = steady_ms();
            tracks = tracker.peek(frame);
            log.track_ms += steady_ms() - t0;
        }
        if (!log.detector_ran) {
            clock.charge(frame_overhead_ms);
            predict.observe(clock.now_ms() - predict_from + camera_ms);
        }
        finish_frame(log, clock, budget, tracks, hooks, counts);
        if (answer_first) work_in();
        counts.detector_runs += log.detections;
        counts.detector_skipped += !log.detector_ran;
        if (hooks.on_log) hooks.on_log(log);
    }
    return counts;
}

}  // namespace atr
