#pragma once
// Tracker interface shared by the budget-aware tracker (this project's design)
// and the ByteTrack baseline.
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "atr/types.hpp"

namespace atr {

struct TrackerConfig {
    // Detections with score >= high_thresh drive the first association and
    // can start tracks; [low_thresh, high_thresh) only rescue existing tracks.
    float high_thresh{0.5f};
    float low_thresh{0.1f};
    float new_track_thresh{0.6f};
    // First-stage gate: 1 - IoU (times score) must be below this.
    float match_thresh{0.8f};
    // Second stage (low-score detections), IoU only.
    float second_match_thresh{0.5f};
    // Tentative tracks vs leftover high detections, IoU only.
    float tentative_match_thresh{0.7f};
    // Detection frames a confirmed track survives without a match.
    int max_misses{30};
    // Consecutive matches before a track is confirmed and reported.
    int n_init{2};
    // Weight of the appearance distance in the first-stage cost (0 = off).
    float appearance_weight{0.3f};
    // Appearance EMA factor for the track descriptor.
    float appearance_momentum{0.9f};
    // Multiply IoU by the detection score in the first and tentative stages, so
    // a weak detection needs more overlap.
    bool fuse_score{true};
    // Mahalanobis gate on the first stage, 0 = off. Off by default: the filter's
    // noise model does not include camera motion, so a 95% gate rejects correct
    // matches whenever the drone turns.
    double gate_chi2{0};
    // After a gap without detections, boxes are grown on each side by this many
    // standard deviations of the track's predicted position before IoU is
    // taken. A small object can move further than its own width during the gap;
    // plain IoU is then zero although the filter considers the detection
    // likely. Frame-by-frame detections use plain IoU. 0 = always plain IoU.
    double uncertainty_margin{1.0};
    // Predict over the time between timestamps. Off: one step per call, however
    // much time has passed, as SORT and ByteTrack do.
    bool real_time_step{true};
    // Count a miss once per detection that did not find the track. On: count
    // every frame time since the last detection, so skipped and dropped frames
    // age a track too.
    bool age_through_gaps{false};
    // Nominal frame rate, used to express timestamp differences in frames.
    double fps{30.0};
    int image_w{0}, image_h{0};
};

class Tracker {
public:
    virtual ~Tracker() = default;
    // `dets` is null when the detector did not run on this frame; then only
    // prediction happens. `image` may be null, which turns appearance off for
    // this frame.
    virtual std::vector<TrackOutput> update(const FrameInfo& frame, const std::vector<Detection>* dets,
                                            const cv::Mat* image) = 0;
    // Tracks at the time of `frame` without changing any state. Detections that
    // arrive later can then still be applied at an earlier time.
    virtual std::vector<TrackOutput> peek(const FrameInfo& frame) const = 0;
    virtual std::string name() const = 0;
    virtual int num_confirmed() const = 0;
};

// kind: "budgeted" (this project) or "bytetrack" (baseline).
std::unique_ptr<Tracker> make_tracker(const std::string& kind, TrackerConfig cfg);

}  // namespace atr
