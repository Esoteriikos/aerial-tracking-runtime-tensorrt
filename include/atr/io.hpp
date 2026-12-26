#pragma once
// File formats: sequence listing, MOTChallenge output, recorded detections,
// JSON-lines decision log.
#include <map>
#include <string>
#include <vector>

#include "atr/types.hpp"

namespace atr {

// Frames of a MOTChallenge-layout sequence directory (<seq>/img1/*.jpg),
// sorted by name, indexed from 1.
std::vector<FrameInfo> list_sequence(const std::string& seq_dir);

// MOTChallenge text: frame,id,x,y,w,h,score,class,-1,predicted. Class is the
// detector's 0-based id; predicted is 1 when no detection backed the box.
void write_mot(const std::string& path, const std::vector<TrackOutput>& rows);

// Detections of one frame and how long the detector took to produce them.
struct FrameDetections {
    std::vector<Detection> dets;
    double detect_ms{0};
};

// A recording is one JSON line per frame, keyed by frame index:
// {"frame":N,"detect_ms":T,"dets":[[x,y,w,h,score,class],...]}
using Recording = std::map<int, FrameDetections>;
Recording read_recording(const std::string& path);
std::string recording_line(int frame, const FrameDetections& f);

// Per-frame decision/latency log, one JSON object per line.
struct FrameLog {
    int frame{0};
    double arrival_ms{0};
    double start_ms{0};
    double end_ms{0};
    bool detector_ran{false};
    std::string reason;
    double slack_ms{0};
    double estimate_ms{0};
    double detect_ms{0};
    int detections{0};         // detector results used on this frame
    int detection_frame{0};    // frame the newest of them belongs to, 0 for none
    double camera_ms{0};       // measured time to follow the camera
    double track_ms{0};        // measured time in the tracker
    double total_ms{0};        // processing time, start -> end
    double latency_ms{0};      // end-to-end, arrival -> end
    bool deadline_missed{false};
    bool shed{false};          // given up: no tracks were produced for it
    int num_dets{0};
    int num_tracks{0};
};
std::string frame_log_json(const FrameLog& f);

}  // namespace atr
