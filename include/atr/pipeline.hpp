#pragma once
// The per-frame loop: wait for arrival, decide, detect or predict, track, log.
// atr_track drives it with a wall clock and a GPU backend, atr_replay with a
// virtual clock and recorded detections.
#include <functional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "atr/io.hpp"
#include "atr/scheduler.hpp"
#include "atr/tracker.hpp"
#include "atr/types.hpp"

namespace atr {

class RunClock {
public:
    virtual ~RunClock() = default;
    virtual double now_ms() const = 0;
    virtual void wait_until(double ms) = 0;
    // Charge `ms` of work that did not take wall time (recorded detections).
    virtual void charge(double ms) = 0;
};

class WallClock final : public RunClock {
public:
    WallClock();
    double now_ms() const override;
    void wait_until(double ms) override;
    void charge(double) override {}

private:
    double origin_ms_;
};

// Moves only when told to, so a run is a pure function of its inputs.
class VirtualClock final : public RunClock {
public:
    double now_ms() const override { return now_; }
    void wait_until(double ms) override { if (ms > now_) now_ = ms; }
    void charge(double ms) override { now_ += ms; }

private:
    double now_{0};
};

struct RunCounts {
    int detector_runs{0};
    int detector_skipped{0};
    int deadline_missed{0};
};

struct RunHooks {
    // Decoded image of the frame, or an empty Mat when none is needed.
    std::function<cv::Mat(const FrameInfo&)> image;
    // Detections for the frame and the detector time in ms.
    std::function<FrameDetections(const FrameInfo&, const cv::Mat&)> detect;
    std::function<void(const FrameLog&)> on_log;
    std::function<void(const std::vector<TrackOutput>&)> on_tracks;
};

// `classes` lists the detector class ids to track; empty keeps all.
// `frame_overhead_ms` is charged to the clock per frame for everything except
// detection (a no-op on the wall clock).
RunCounts run_sequence(const std::vector<FrameInfo>& schedule, const BudgetConfig& budget,
                       const std::vector<int>& classes, double frame_overhead_ms, Tracker& tracker,
                       RunClock& clock, const RunHooks& hooks);

}  // namespace atr
