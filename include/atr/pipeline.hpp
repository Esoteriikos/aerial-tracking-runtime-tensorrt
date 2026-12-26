#pragma once
// The frame loop, in two forms. run_sequence detects inside the loop: wait for
// arrival, decide, detect or predict, track, log. run_sequence_beside leaves the
// detector on its own thread and answers every frame by its deadline.
// atr_track drives it with a wall clock and a GPU backend, atr_replay with a
// virtual clock and recorded detections.
#include <functional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "atr/clock.hpp"
#include "atr/detector_worker.hpp"
#include "atr/io.hpp"
#include "atr/scheduler.hpp"
#include "atr/tracker.hpp"
#include "atr/types.hpp"

namespace atr {

struct RunCounts {
    int detector_runs{0};
    int detector_skipped{0};  // frames answered without a new detection
    int deadline_missed{0};   // answered, but late
    int shed{0};              // given up without an answer
};

struct RunHooks {
    // Decoded image of the frame, or an empty Mat when none is needed.
    std::function<cv::Mat(const FrameInfo&)> image;
    // Where the camera looks on this frame. Not called for shed frames.
    std::function<View(const FrameInfo&, const cv::Mat&)> view;
    // Detections for the frame and the detector time in ms.
    DetectFn detect;
    std::function<void(const FrameLog&)> on_log;
    std::function<void(const std::vector<TrackOutput>&)> on_tracks;
};

// `classes` lists the detector class ids to track; empty keeps all.
// `frame_overhead_ms` is charged to the clock per frame for everything except
// detection (a no-op on the wall clock).
RunCounts run_sequence(const std::vector<FrameInfo>& schedule, const BudgetConfig& budget,
                       const std::vector<int>& classes, double frame_overhead_ms, Tracker& tracker,
                       RunClock& clock, const RunHooks& hooks);

// Where a result that comes back late enters the tracks.
enum class LateResult {
    AtCapture,  // at the time of the frame the detector saw; then predict to now
    AsCurrent,  // as if it had been seen on the current frame
};

// The detector works on the newest frame it can get. A frame waits for its own
// result only when that is expected before the deadline, and never past it;
// otherwise its tracks are predicted from the last result. Needs a budget.
//
// When frames arrive faster than the loop can answer them, a frame that can no
// longer meet its deadline is shed: it gets no tracks and costs no time, so the
// delay does not pass on to the frames behind it.
// `hooks.detect` is not used: detections come from `worker`.
RunCounts run_sequence_beside(const std::vector<FrameInfo>& schedule, const BudgetConfig& budget, LateResult late,
                              const std::vector<int>& classes, double frame_overhead_ms, Tracker& tracker,
                              RunClock& clock, DetectorWorker& worker, const RunHooks& hooks);

}  // namespace atr
