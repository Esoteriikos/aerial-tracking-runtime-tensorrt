#pragma once
// Failure injection for replaying a sequence: drop frames and jitter arrival
// timestamps. Deterministic for a given seed.
#include <cstdint>
#include <vector>

#include "atr/types.hpp"

namespace atr {

struct ReplayConfig {
    double fps{30.0};
    double drop_rate{0};        // long-run fraction of frames that never arrive
    int burst_len{1};           // drops come in bursts of this many frames
    double jitter_ms{0};        // std-dev of Gaussian jitter on the timestamps
    std::uint64_t seed{1};
};

// Build the arrival schedule from the sequence frames: fills timestamp_s and
// removes dropped frames. Frame indices stay those of the original sequence.
std::vector<FrameInfo> make_schedule(const std::vector<FrameInfo>& frames, const ReplayConfig& cfg);

}  // namespace atr
