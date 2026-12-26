#include "atr/io.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <stdexcept>

#include <nlohmann/json.hpp>

namespace atr {

namespace fs = std::filesystem;

std::vector<FrameInfo> list_sequence(const std::string& seq_dir) {
    fs::path dir = fs::path(seq_dir) / "img1";
    if (!fs::is_directory(dir)) dir = seq_dir;
    std::vector<std::string> names;
    for (const auto& e : fs::directory_iterator(dir)) {
        const auto ext = e.path().extension().string();
        if (ext == ".jpg" || ext == ".jpeg" || ext == ".png") names.push_back(e.path().string());
    }
    std::sort(names.begin(), names.end());
    std::vector<FrameInfo> out;
    out.reserve(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
        FrameInfo f;
        f.index = static_cast<int>(i) + 1;
        f.path = names[i];
        f.timestamp_s = 0;
        out.push_back(f);
    }
    return out;
}

void write_mot(const std::string& path, const std::vector<TrackOutput>& rows) {
    std::ofstream f(path);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.setf(std::ios::fixed);
    f.precision(2);
    for (const auto& r : rows) {
        f << r.frame << ',' << r.id << ',' << r.box.x << ',' << r.box.y << ',' << r.box.w << ','
          << r.box.h << ',' << r.score << ',' << r.class_id << ",-1," << (r.predicted ? 1 : 0) << '\n';
    }
}

Recording read_recording(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot read " + path);
    Recording rec;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        const auto j = nlohmann::json::parse(line);
        FrameDetections fd;
        fd.detect_ms = j.value("detect_ms", 0.0);
        for (const auto& d : j.at("dets")) {
            fd.dets.push_back(Detection{
                Box{d[0].get<float>(), d[1].get<float>(), d[2].get<float>(), d[3].get<float>()},
                d[4].get<float>(), d[5].get<int>()});
        }
        rec[j.at("frame").get<int>()] = std::move(fd);
    }
    return rec;
}

std::string recording_line(int frame, const FrameDetections& f) {
    // Two decimals of a pixel and four of a score are enough and keep files small.
    auto round_to = [](double v, double k) { return std::round(v * k) / k; };
    nlohmann::json dets = nlohmann::json::array();
    for (const auto& d : f.dets) {
        dets.push_back({round_to(d.box.x, 100), round_to(d.box.y, 100), round_to(d.box.w, 100),
                        round_to(d.box.h, 100), round_to(d.score, 10000), d.class_id});
    }
    return nlohmann::json{{"frame", frame}, {"detect_ms", round_to(f.detect_ms, 1000)}, {"dets", dets}}.dump();
}

std::string frame_log_json(const FrameLog& f) {
    nlohmann::json j{
        {"frame", f.frame},
        {"arrival_ms", f.arrival_ms},
        {"start_ms", f.start_ms},
        {"end_ms", f.end_ms},
        {"detector_ran", f.detector_ran},
        {"reason", f.reason},
        {"slack_ms", f.slack_ms},
        {"estimate_ms", f.estimate_ms},
        {"detect_ms", f.detect_ms},
        {"detections", f.detections},
        {"detection_frame", f.detection_frame},
        {"camera_ms", f.camera_ms},
        {"track_ms", f.track_ms},
        {"total_ms", f.total_ms},
        {"latency_ms", f.latency_ms},
        {"deadline_missed", f.deadline_missed},
        {"shed", f.shed},
        {"num_dets", f.num_dets},
        {"num_tracks", f.num_tracks},
    };
    return j.dump();
}

}  // namespace atr
