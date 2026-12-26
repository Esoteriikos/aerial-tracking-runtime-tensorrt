// Run a tracker and the budget scheduler over recorded detections, optionally
// with dropped frames and timestamp jitter. Time comes from the recording, so
// the same inputs always give the same decisions and tracks.
#include <opencv2/imgcodecs.hpp>

#include "options.hpp"

int main(int argc, char** argv) try {
    app::Options o;
    std::string detections;
    double detect_ms = -1;
    double overhead_ms = 1.0;
    auto h = app::common_handlers(o);
    h["--detections"] = [&](const std::string& v) { detections = v; };
    h["--detect-ms"] = [&](const std::string& v) { detect_ms = std::stod(v); };
    h["--overhead-ms"] = [&](const std::string& v) { overhead_ms = std::stod(v); };
    h["--drop-rate"] = [&](const std::string& v) { o.replay.drop_rate = std::stod(v); };
    h["--burst-len"] = [&](const std::string& v) { o.replay.burst_len = std::stoi(v); };
    h["--jitter-ms"] = [&](const std::string& v) { o.replay.jitter_ms = std::stod(v); };
    h["--seed"] = [&](const std::string& v) { o.replay.seed = std::stoull(v); };
    const std::string help = std::string("atr_replay --detections FILE [options]\n") +
        "  --detections FILE       recording written by atr_track --record\n"
        "  --detect-ms T           use T for every detector time instead of the recorded one\n"
        "  --overhead-ms T         time charged per frame besides detection (default 1)\n"
        "  --drop-rate P           fraction of frames that never arrive\n"
        "  --burst-len N           drop frames in runs of N (default 1)\n"
        "  --jitter-ms S           standard deviation of timestamp jitter\n"
        "  --seed N                seed for drops and jitter (default 1)\n" + app::kCommonHelp +
        "Without --seq no image is read and appearance matching is off.\n";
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
    const bool use_images = !o.seq.empty() && o.tracker == "budgeted" && o.track.appearance_weight > 0;
    if (!o.seq.empty()) {
        const cv::Mat first = cv::imread(frames.front().path);
        o.track.image_w = first.cols;
        o.track.image_h = first.rows;
    }

    const auto schedule = atr::make_schedule(frames, o.replay);
    auto tracker = atr::make_tracker(o.tracker, o.track);
    app::RunOutput output(o.out);
    atr::RunHooks hooks;
    output.attach(hooks);
    if (use_images) {
        hooks.image = [](const atr::FrameInfo& f) {
            cv::Mat m = cv::imread(f.path);
            if (m.empty()) throw std::runtime_error("cannot read " + f.path);
            return m;
        };
    }
    hooks.detect = [&](const atr::FrameInfo& f, const cv::Mat&) {
        atr::FrameDetections d = rec.at(f.index);
        if (detect_ms >= 0) d.detect_ms = detect_ms;
        return d;
    };
    o.budget.overhead_ms = overhead_ms;
    atr::VirtualClock clock;
    atr::RunCounts counts;
    if (o.beside()) {
        atr::RecordedDetector worker(hooks.detect, clock);
        counts = atr::run_sequence_beside(schedule, o.budget, o.late(), o.classes, overhead_ms, *tracker, clock, worker, hooks);
    } else {
        counts = atr::run_sequence(schedule, o.budget, o.classes, overhead_ms, *tracker, clock, hooks);
    }
    output.finish(o, frames.size(), schedule.size(), counts, {
        {"mode", "replay"}, {"detections", detections}, {"detect_ms_override", detect_ms},
        {"overhead_ms", overhead_ms}, {"drop_rate", o.replay.drop_rate}, {"burst_len", o.replay.burst_len},
        {"jitter_ms", o.replay.jitter_ms}, {"seed", o.replay.seed}, {"appearance", use_images}});
    return 0;
} catch (const std::exception& e) {
    std::cerr << "atr_replay: " << e.what() << "\n";
    return 1;
}
