#include <catch2/catch_test_macros.hpp>

#include <cstdio>
#include <filesystem>
#include <fstream>

#include <nlohmann/json.hpp>

#include "atr/io.hpp"

using namespace atr;

TEST_CASE("recording round trip keeps boxes, scores and detector time") {
    const auto path = (std::filesystem::temp_directory_path() / "atr_recording_test.jsonl").string();
    {
        std::ofstream f(path);
        f << recording_line(1, {{{{1, 2, 3, 4}, 0.5f, 3}}, 6.25}) << '\n' << recording_line(3, {}) << '\n';
    }
    const auto rec = read_recording(path);
    REQUIRE(rec.size() == 2);
    REQUIRE(rec.at(1).detect_ms == 6.25);
    REQUIRE(rec.at(1).dets.size() == 1);
    REQUIRE(rec.at(1).dets[0].class_id == 3);
    REQUIRE(rec.at(1).dets[0].box.w == 3.0f);
    REQUIRE(rec.at(3).dets.empty());
    std::remove(path.c_str());
    REQUIRE_THROWS(read_recording(path));
}

TEST_CASE("mot writer emits one row per track with VisDrone class column") {
    const auto path = (std::filesystem::temp_directory_path() / "atr_mot_test.txt").string();
    write_mot(path, {{7, 12, {10, 20, 30, 40}, 0.9f, 3, false}});
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    REQUIRE(line == "7,12,10.00,20.00,30.00,40.00,0.90,3,-1,0");
    std::remove(path.c_str());
}

TEST_CASE("frame log is valid json with the decision fields") {
    FrameLog fl;
    fl.frame = 5; fl.detector_ran = false; fl.reason = "late_arrival"; fl.latency_ms = 12.5;
    auto j = nlohmann::json::parse(frame_log_json(fl));
    REQUIRE(j["frame"] == 5);
    REQUIRE(j["detector_ran"] == false);
    REQUIRE(j["reason"] == "late_arrival");
    REQUIRE(j["latency_ms"] == 12.5);
}
