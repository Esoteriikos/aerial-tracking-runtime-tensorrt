// Replay a stereo sequence, optionally with faults, and write the camera poses.
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/imgcodecs.hpp>

#include "atr/stereo.hpp"

namespace fs = std::filesystem;

namespace {

constexpr const char* kHelp =
    "atr_stereo --seq DIR [options]\n"
    "  --seq DIR        sequence in KITTI odometry layout: image_0, image_1, times.txt, calib.txt\n"
    "  --out DIR        output directory (default out)\n"
    "  --bridge 0|1     1: check every frame and bridge the bad ones (default)\n"
    "                   0: plain frame-to-frame odometry\n"
    "  --drop-rate P    share of frames that never arrive\n"
    "  --lag-rate P     share of frames whose right image is one frame old\n"
    "  --dark-rate P    share of frames that are dark\n"
    "  --burst-len N    faults last N frames (default 1)\n"
    "  --seed N         seed for the faults (default 1)\n"
    "  --max-frames N   stop after N frames of the sequence\n";

atr::StereoCamera read_calibration(const fs::path& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    std::map<std::string, std::vector<double>> p;
    for (std::string line; std::getline(in, line);) {
        std::istringstream ss(line);
        std::string key;
        ss >> key;
        for (double v; ss >> v;) p[key].push_back(v);
    }
    if (p["P0:"].size() != 12 || p["P1:"].size() != 12) throw std::runtime_error("no P0 and P1 in " + path.string());
    return {p["P0:"][0], p["P0:"][2], p["P0:"][6], (p["P0:"][3] - p["P1:"][3]) / p["P1:"][0]};
}

std::string image_name(int index) {
    std::ostringstream s;
    s << std::setw(6) << std::setfill('0') << index << ".png";
    return s.str();
}

cv::Mat read_grey(const fs::path& path) {
    cv::Mat m = cv::imread(path.string(), cv::IMREAD_GRAYSCALE);
    if (m.empty()) throw std::runtime_error("cannot read " + path.string());
    return m;
}

}  // namespace

int main(int argc, char** argv) try {
    fs::path seq, out = "out";
    atr::StereoFaults faults;
    atr::StereoConfig config;
    size_t max_frames = 0;
    const std::map<std::string, std::function<void(const std::string&)>> options{
        {"--seq", [&](const std::string& v) { seq = v; }},
        {"--out", [&](const std::string& v) { out = v; }},
        {"--bridge", [&](const std::string& v) { config.bridge = std::stoi(v) != 0; }},
        {"--drop-rate", [&](const std::string& v) { faults.drop_rate = std::stod(v); }},
        {"--lag-rate", [&](const std::string& v) { faults.lag_rate = std::stod(v); }},
        {"--dark-rate", [&](const std::string& v) { faults.dark_rate = std::stod(v); }},
        {"--burst-len", [&](const std::string& v) { faults.burst_len = std::stoi(v); }},
        {"--seed", [&](const std::string& v) { faults.seed = std::stoull(v); }},
        {"--max-frames", [&](const std::string& v) { max_frames = std::stoul(v); }},
    };
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (key == "-h" || key == "--help") { std::cout << kHelp; return 0; }
        const auto it = options.find(key);
        if (it == options.end() || i + 1 >= argc) { std::cerr << "bad option " << key << "\n" << kHelp; return 2; }
        it->second(argv[i + 1]);
    }
    if (seq.empty()) { std::cerr << kHelp; return 2; }

    std::ifstream time_file(seq / "times.txt");
    std::vector<double> times;
    for (double t; time_file >> t;) times.push_back(t);
    if (times.empty()) throw std::runtime_error("no times.txt in " + seq.string());
    if (max_frames > 0 && times.size() > max_frames) times.resize(max_frames);

    atr::StereoOdometry odometry(read_calibration(seq / "calib.txt"), config);
    fs::create_directories(out);
    std::ofstream log(out / "poses.jsonl");
    if (!log) throw std::runtime_error("cannot write to " + out.string());
    std::map<std::string, int> sources;
    const auto schedule = atr::make_stereo_schedule(times, faults);
    for (const auto& f : schedule) {
        cv::Mat left = read_grey(seq / "image_0" / image_name(f.index));
        cv::Mat right = read_grey(seq / "image_1" / image_name(f.right_index));
        if (f.dark) {
            // Almost closed shutter: a fiftieth of the light, rounded to whole levels.
            left.convertTo(left, -1, 0.02);
            right.convertTo(right, -1, 0.02);
        }
        const auto p = odometry.advance(f, left, right);
        ++sources[p.source];
        nlohmann::json pose = nlohmann::json::array();
        for (int i = 0; i < 12; ++i) pose.push_back(p.pose(i / 4, i % 4));
        log << nlohmann::json{{"frame", p.index}, {"time_s", p.timestamp_s}, {"source", p.source},
                              {"right_frame", f.right_index}, {"dark", f.dark}, {"inliers", p.inliers},
                              {"row_error_px", p.row_error_px}, {"ms", p.ms}, {"pose", pose}}.dump() << '\n';
    }
    const nlohmann::json summary{
        {"sequence", seq.filename().string()}, {"bridge", config.bridge}, {"drop_rate", faults.drop_rate},
        {"lag_rate", faults.lag_rate}, {"dark_rate", faults.dark_rate}, {"burst_len", faults.burst_len},
        {"seed", faults.seed}, {"frames_total", times.size()}, {"frames_delivered", schedule.size()}, {"sources", sources}};
    std::ofstream(out / "summary.json") << summary.dump(2) << '\n';
    std::cout << summary.dump(2) << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "atr_stereo: " << e.what() << "\n";
    return 1;
}
