#include "atr/replay.hpp"

#include <algorithm>
#include <random>

namespace atr {

std::vector<FrameInfo> make_schedule(const std::vector<FrameInfo>& frames, const ReplayConfig& cfg) {
    std::mt19937_64 rng(cfg.seed);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    std::normal_distribution<double> jitter(0.0, cfg.jitter_ms / 1000.0);

    std::vector<FrameInfo> out;
    out.reserve(frames.size());
    // Chance of starting a burst such that the long-run fraction of dropped
    // frames equals drop_rate.
    const double len = std::max(1, cfg.burst_len);
    const double start_p = cfg.drop_rate > 0 ? cfg.drop_rate / (len * (1.0 - cfg.drop_rate) + cfg.drop_rate) : 0.0;
    int burst_left = 0;
    double last_t = -1;
    for (size_t i = 0; i < frames.size(); ++i) {
        FrameInfo f = frames[i];
        f.timestamp_s = static_cast<double>(i) / cfg.fps;
        if (cfg.jitter_ms > 0) f.timestamp_s += jitter(rng);
        // Arrival order is preserved: jitter cannot reorder frames.
        if (f.timestamp_s < last_t) f.timestamp_s = last_t;
        if (f.timestamp_s < 0) f.timestamp_s = 0;
        last_t = f.timestamp_s;

        bool drop = false;
        if (burst_left > 0) {
            drop = true;
            --burst_left;
        } else if (start_p > 0 && i > 0 && uni(rng) < start_p) {
            drop = true;
            burst_left = cfg.burst_len - 1;
        }
        if (!drop) out.push_back(f);
    }
    return out;
}

}  // namespace atr
