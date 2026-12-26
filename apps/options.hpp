#pragma once
// Options and output files shared by atr_track and atr_replay.
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "atr/camera_motion.hpp"
#include "atr/io.hpp"
#include "atr/pipeline.hpp"
#include "atr/replay.hpp"
#include "atr/scheduler.hpp"
#include "atr/tracker.hpp"

namespace app {

struct Options {
    std::string seq, out{"out"}, tracker{"budgeted"};
    atr::BudgetConfig budget;
    atr::ReplayConfig replay;
    atr::TrackerConfig track;
    std::vector<int> classes{0, 3, 4, 5, 8};  // pedestrian, car, van, truck, bus
    int max_frames{0};
    std::string late_results{"rewind"};
    bool camera_motion{true};
    // Only this project's tracker follows the camera.
    bool follow_camera() const { return camera_motion && tracker == "budgeted"; }

    // The detector runs beside the loop when there is a deadline to keep.
    bool beside() const { return budget.budget_ms > 0 && late_results != "skip"; }
    atr::LateResult late() const {
        return late_results == "current" ? atr::LateResult::AsCurrent : atr::LateResult::AtCapture;
    }
};

using Handlers = std::map<std::string, std::function<void(const std::string&)>>;

inline Handlers common_handlers(Options& o) {
    return {
        {"--seq", [&](const std::string& v) { o.seq = v; }},
        {"--out", [&](const std::string& v) { o.out = v; }},
        {"--tracker", [&](const std::string& v) { o.tracker = v; }},
        {"--budget-ms", [&](const std::string& v) { o.budget.budget_ms = std::stod(v); }},
        {"--max-skip", [&](const std::string& v) { o.budget.max_skip = std::stoi(v); }},
        {"--late-results", [&](const std::string& v) {
             if (v != "rewind" && v != "current" && v != "skip") throw std::invalid_argument(v);
             o.late_results = v;
         }},
        {"--fps", [&](const std::string& v) { o.replay.fps = o.track.fps = std::stod(v); }},
        {"--appearance-weight", [&](const std::string& v) { o.track.appearance_weight = std::stof(v); }},
        {"--uncertainty-margin", [&](const std::string& v) { o.track.uncertainty_margin = std::stod(v); }},
        {"--fuse-score", [&](const std::string& v) { o.track.fuse_score = std::stoi(v) != 0; }},
        {"--real-time-step", [&](const std::string& v) { o.track.real_time_step = std::stoi(v) != 0; }},
        {"--age-through-gaps", [&](const std::string& v) { o.track.age_through_gaps = std::stoi(v) != 0; }},
        {"--camera-motion", [&](const std::string& v) { o.camera_motion = std::stoi(v) != 0; }},
        {"--gate-chi2", [&](const std::string& v) { o.track.gate_chi2 = std::stod(v); }},
        {"--max-frames", [&](const std::string& v) { o.max_frames = std::stoi(v); }},
        {"--classes", [&](const std::string& v) {
             o.classes.clear();
             std::stringstream ss(v);
             for (std::string c; std::getline(ss, c, ',');) o.classes.push_back(std::stoi(c));
         }},
    };
}

inline constexpr const char* kCommonHelp =
    "  --seq DIR               sequence directory with img1/*.jpg\n"
    "  --out DIR               output directory (default out)\n"
    "  --tracker NAME          budgeted (default) or bytetrack\n"
    "  --budget-ms N           per-frame budget, 0 for none (default 0)\n"
    "  --late-results MODE     what to do when a detection misses the deadline:\n"
    "                            rewind   apply it at the frame it saw, then predict to now (default)\n"
    "                            current  apply it as if it belonged to the current frame\n"
    "                            skip     run the detector inside the loop, only when it fits\n"
    "  --max-skip N            with skip: force a detection after N skipped frames (default 20)\n"
    "  --fps N                 frame rate of the sequence (default 30)\n"
    "  --appearance-weight W   weight of colour appearance in matching (default 0.3)\n"
    "  --uncertainty-margin K  after a detection gap, grow boxes by K deviations (default 1)\n"
    "  --fuse-score 0|1        weigh IoU by the detection score (default 1)\n"
    "  --real-time-step 0|1    predict over the time between timestamps, not one step (default 1)\n"
    "  --age-through-gaps 0|1  let frames without a detection count as misses (default 0)\n"
    "  --camera-motion 0|1     measure how the camera moved and move the tracks with it (default 1)\n"
    "  --gate-chi2 G           reject matches beyond this Mahalanobis distance, 0 for none (default 0)\n"
    "  --classes A,B           detector class ids to track (default 0,3,4,5,8)\n"
    "  --max-frames N          stop after N frames\n";

// Every option takes one value. Prints `help` and exits on -h or a bad argument.
inline void parse(int argc, char** argv, const Handlers& handlers, const std::string& help) {
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "-h" || key == "--help") { std::cout << help; std::exit(0); }
        const auto it = handlers.find(key);
        if (it == handlers.end() || i + 1 >= argc) {
            std::cerr << (it == handlers.end() ? "unknown option " : "missing value for ") << key << "\n" << help;
            std::exit(2);
        }
        try {
            it->second(argv[++i]);
        } catch (const std::exception&) {
            std::cerr << "bad value for " << key << ": " << argv[i] << "\n";
            std::exit(2);
        }
    }
}

// Every image of the schedule in memory, so that decoding cannot hold up a run
// that is meant to load the runtime.
class PreloadedImages {
public:
    explicit PreloadedImages(const std::vector<atr::FrameInfo>& frames) {
        for (const auto& f : frames) {
            cv::Mat m = cv::imread(f.path);
            if (m.empty()) throw std::runtime_error("cannot read " + f.path);
            images_[f.index] = std::move(m);
        }
    }
    cv::Mat at(const atr::FrameInfo& f) const { return images_.at(f.index); }

private:
    std::map<int, cv::Mat> images_;
};

// track.txt, latency.jsonl and summary.json of one run.
class RunOutput {
public:
    explicit RunOutput(const std::string& dir) : dir_(dir) {
        std::filesystem::create_directories(dir_);
        log_.open(dir_ / "latency.jsonl");
        if (!log_) throw std::runtime_error("cannot write to " + dir);
    }
    void attach(atr::RunHooks& hooks) {
        hooks.on_log = [this](const atr::FrameLog& l) { log_ << atr::frame_log_json(l) << '\n'; };
        hooks.on_tracks = [this](const std::vector<atr::TrackOutput>& t) { tracks_.insert(tracks_.end(), t.begin(), t.end()); };
    }
    void finish(const Options& o, size_t total, size_t delivered, const atr::RunCounts& c, nlohmann::json extra) {
        atr::write_mot((dir_ / "track.txt").string(), tracks_);
        nlohmann::json s{
            {"sequence", std::filesystem::path(o.seq).filename().string()},
            {"tracker", o.tracker}, {"budget_ms", o.budget.budget_ms}, {"max_skip", o.budget.max_skip},
            {"late_results", o.beside() ? o.late_results : (o.budget.budget_ms > 0 ? "skip" : "none")},
            {"fps", o.replay.fps}, {"appearance_weight", o.track.appearance_weight},
            {"camera_motion", o.follow_camera()},
            {"frames_total", total}, {"frames_delivered", delivered},
            {"detector_runs", c.detector_runs}, {"detector_skipped", c.detector_skipped},
            {"deadline_missed", c.deadline_missed}, {"shed", c.shed},
        };
        s.update(extra);
        std::ofstream(dir_ / "summary.json") << s.dump(2) << '\n';
        std::cout << s.dump(2) << '\n';
    }

private:
    std::filesystem::path dir_;
    std::ofstream log_;
    std::vector<atr::TrackOutput> tracks_;
};

}  // namespace app
