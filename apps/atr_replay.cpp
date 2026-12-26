// Run a tracker and the budget scheduler over recorded detections, optionally
// with dropped frames and timestamp jitter. By default time comes from the
// recording, so the same inputs always give the same decisions and tracks. With
// --clock wall the run takes real time and measures the frame loop itself: each
// recorded result is held back for its detector time.
#include <chrono>
#include <memory>
#include <thread>

#include <opencv2/imgcodecs.hpp>

#include "options.hpp"

int main(int argc, char** argv) try {
    app::Options o;
    std::string detections;
    double detect_ms = -1;
    double overhead_ms = 1.0;
    bool wall = false;
    auto h = app::common_handlers(o);
    h["--detections"] = [&](const std::string& v) { detections = v; };
    h["--detect-ms"] = [&](const std::string& v) { detect_ms = std::stod(v); };
    h["--clock"] = [&](const std::string& v) {
        if (v != "wall" && v != "virtual") throw std::invalid_argument(v);
        wall = v == "wall";
    };
    h["--overhead-ms"] = [&](const std::string& v) { overhead_ms = std::stod(v); };
    h["--drop-rate"] = [&](const std::string& v) { o.replay.drop_rate = std::stod(v); };
    h["--burst-len"] = [&](const std::string& v) { o.replay.burst_len = std::stoi(v); };
    h["--jitter-ms"] = [&](const std::string& v) { o.replay.jitter_ms = std::stod(v); };
    h["--seed"] = [&](const std::string& v) { o.replay.seed = std::stoull(v); };
    const std::string help = std::string("atr_replay --detections FILE [options]\n") +
        "  --detections FILE       recording written by atr_track --record\n"
        "  --detect-ms T           use T for every detector time instead of the recorded one\n"
        "  --clock virtual|wall    virtual: repeatable (default); wall: real time, measures the frame loop\n"
        "  --overhead-ms T         time charged per frame besides detection (default 1)\n"
        "  --drop-rate P           fraction of frames that never arrive\n"
        "  --burst-len N           drop frames in runs of N (default 1)\n"
        "  --jitter-ms S           standard deviation of timestamp jitter\n"
        "  --seed N                seed for drops and jitter (default 1)\n" + app::kCommonHelp +
        "Without --seq no image is read, and colour and camera motion are off.\n";
    app::parse(argc, argv, h, help);
    if (detections.empty()) { std::cerr << help; return 2; }

    const atr::Recording rec = atr::read_recording(detections);
    std::vector<atr::FrameInfo> frames;
    if (!o.seq.empty()) {
        frames = atr::list_sequence(o.seq);
    } else {
        for (const auto& [index, unused] : rec) { atr::FrameInfo f; f.index = index; frames.push_back(f); }
    }
    if (frames.empty()) throw std::runtime_error("no frames");
    if (o.max_frames > 0 && frames.size() > static_cast<size_t>(o.max_frames)) frames.resize(o.max_frames);
    for (const auto& f : frames) {
        if (!rec.contains(f.index)) throw std::runtime_error("recording has no frame " + std::to_string(f.index));
    }
    const bool use_images = !o.seq.empty() && o.tracker == "budgeted" && (o.track.appearance_weight > 0 || o.camera_motion);
    if (!o.seq.empty()) {
        const cv::Mat first = cv::imread(frames.front().path);
        o.track.image_w = first.cols;
        o.track.image_h = first.rows;
    }

    const auto schedule = atr::make_schedule(frames, o.replay);
    std::unique_ptr<app::PreloadedImages> images;
    if (use_images && wall) images = std::make_unique<app::PreloadedImages>(schedule);
    auto tracker = atr::make_tracker(o.tracker, o.track);
    app::RunOutput output(o.out);
    atr::RunHooks hooks;
    output.attach(hooks);
    if (use_images) {
        hooks.image = [&](const atr::FrameInfo& f) {
            if (images) return images->at(f);
            cv::Mat m = cv::imread(f.path);
            if (m.empty()) throw std::runtime_error("cannot read " + f.path);
            return m;
        };
    }
    atr::CameraMotion camera;
    if (use_images && o.follow_camera()) {
        hooks.view = [&](const atr::FrameInfo&, const cv::Mat& image) { return camera.advance(image); };
    }
    hooks.detect = [&](const atr::FrameInfo& f, const cv::Mat&) {
        atr::FrameDetections d = rec.at(f.index);
        if (detect_ms >= 0) d.detect_ms = detect_ms;
        if (wall) std::this_thread::sleep_for(std::chrono::duration<double, std::milli>(d.detect_ms));
        return d;
    };
    o.budget.overhead_ms = overhead_ms;
    std::unique_ptr<atr::RunClock> own_clock;
    if (wall) own_clock = std::make_unique<atr::WallClock>();
    else own_clock = std::make_unique<atr::VirtualClock>();
    atr::RunClock& clock = *own_clock;
    atr::RunCounts counts;
    if (o.beside()) {
        std::unique_ptr<atr::DetectorWorker> worker;
        if (wall) worker = std::make_unique<atr::ThreadedDetector>(hooks.detect, clock);
        else worker = std::make_unique<atr::RecordedDetector>(hooks.detect, clock);
        counts = atr::run_sequence_beside(schedule, o.budget, o.late(), o.classes, overhead_ms, *tracker, clock, *worker, hooks);
    } else {
        counts = atr::run_sequence(schedule, o.budget, o.classes, overhead_ms, *tracker, clock, hooks);
    }
    output.finish(o, frames.size(), schedule.size(), counts, {
        {"mode", "replay"}, {"clock", wall ? "wall" : "virtual"}, {"detections", detections}, {"detect_ms_override", detect_ms},
        {"overhead_ms", overhead_ms}, {"drop_rate", o.replay.drop_rate}, {"burst_len", o.replay.burst_len},
        {"jitter_ms", o.replay.jitter_ms}, {"seed", o.replay.seed}, {"images", use_images}});
    return 0;
} catch (const std::exception& e) {
    std::cerr << "atr_replay: " << e.what() << "\n";
    return 1;
}
