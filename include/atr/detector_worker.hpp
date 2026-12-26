#pragma once
// The detector beside the frame loop. The loop hands over each new frame and
// goes on; results come back when they are ready, usually for an older frame.
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <opencv2/core.hpp>

#include "atr/clock.hpp"
#include "atr/io.hpp"
#include "atr/types.hpp"

namespace atr {

struct DetectionJob {
    FrameInfo frame;
    cv::Mat image;
};

struct DetectionResult {
    FrameInfo frame;  // the frame the detector looked at
    cv::Mat image;
    FrameDetections found;
};

using DetectFn = std::function<FrameDetections(const FrameInfo&, const cv::Mat&)>;

class DetectorWorker {
public:
    virtual ~DetectorWorker() = default;
    // Hand over the newest frame. An idle detector starts on it at once. A busy
    // one starts on it when it is done, unless a newer frame has replaced it.
    virtual void offer(DetectionJob job) = 0;
    // When the detection under way started, if there is one.
    virtual std::optional<double> busy_since_ms() = 0;
    // Block until the result for `frame` is ready or the clock reads `until_ms`.
    virtual void wait(int frame, double until_ms) = 0;
    // Results that are ready, oldest first.
    virtual std::vector<DetectionResult> take() = 0;
};

// Runs `detect` on its own thread. Used with the wall clock.
class ThreadedDetector final : public DetectorWorker {
public:
    ThreadedDetector(DetectFn detect, const RunClock& clock);
    ~ThreadedDetector() override;
    void offer(DetectionJob job) override;
    std::optional<double> busy_since_ms() override;
    void wait(int frame, double until_ms) override;
    std::vector<DetectionResult> take() override;  // rethrows what `detect` threw

private:
    void loop(std::stop_token stop);

    DetectFn detect_;
    const RunClock& clock_;
    std::mutex m_;
    std::condition_variable_any wake_, ready_;
    std::optional<DetectionJob> waiting_;
    int running_frame_{-1};
    double running_since_{0};
    std::deque<DetectionResult> done_;
    std::exception_ptr error_;
    std::jthread thread_;  // last member: joined before the rest is destroyed
};

// Returns recorded detections after their recorded time on a virtual clock.
class RecordedDetector final : public DetectorWorker {
public:
    RecordedDetector(DetectFn recorded, RunClock& clock) : recorded_(std::move(recorded)), clock_(clock) {}
    void offer(DetectionJob job) override;
    std::optional<double> busy_since_ms() override;
    void wait(int frame, double until_ms) override;
    std::vector<DetectionResult> take() override;

private:
    struct Running {
        DetectionResult result;
        double start_ms{0}, end_ms{0};
    };
    void start(DetectionJob job, double at_ms);
    void settle();  // finish and start whatever happened up to now

    DetectFn recorded_;
    RunClock& clock_;
    std::optional<DetectionJob> waiting_;
    std::optional<Running> running_;
    std::vector<DetectionResult> done_;
};

}  // namespace atr
