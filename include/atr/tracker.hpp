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
    // First-stage cost gate: 1 - IoU (blended with appearance) must be below this.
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
    // Mahalanobis gate (chi-square 4 dof, 95%) on the first stage.
    double gate_chi2{9.4877};
    // Boxes are grown on each side by this many standard deviations of the
    // track's predicted position before IoU is taken. A small object can move
    // further than its own width between two detections; plain IoU is then zero
    // although the filter considers the detection likely. 0 = plain IoU.
    double uncertainty_margin{1.0};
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
    virtual std::string name() const = 0;
    virtual int num_confirmed() const = 0;
};

// kind: "budgeted" (this project) or "bytetrack" (baseline).
std::unique_ptr<Tracker> make_tracker(const std::string& kind, TrackerConfig cfg);

}  // namespace atr
