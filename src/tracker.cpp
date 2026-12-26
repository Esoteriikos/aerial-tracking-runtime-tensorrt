#include "atr/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "atr/appearance.hpp"
#include "atr/hungarian.hpp"
#include "atr/kalman.hpp"

namespace atr {

namespace {

enum class State { Tentative, Confirmed, Lost };

struct Track {
    int id{0};
    KalmanBox kf;
    State state{State::Tentative};
    int hits{0};            // consecutive matches
    int misses{0};          // detection frames unmatched since last match
    int first_match{0};     // ByteTrack: call number of the first match
    int last_match{0};      // ByteTrack: call number of the last match
    float score{0};
    int class_id{-1};
    std::vector<int> class_votes;
    std::vector<float> feature;
    bool matched_this_frame{false};

    void vote_class(int c) {
        if (c < 0) return;
        if (static_cast<int>(class_votes.size()) <= c) class_votes.resize(c + 1, 0);
        class_votes[c]++;
        class_id = static_cast<int>(std::max_element(class_votes.begin(), class_votes.end()) - class_votes.begin());
    }
};

class BaseTracker : public Tracker {
public:
    explicit BaseTracker(TrackerConfig cfg) : cfg_(cfg) {}

    int num_confirmed() const override {
        int n = 0;
        for (const auto& t : tracks_) n += (t.state == State::Confirmed);
        return n;
    }

protected:
    TrackerConfig cfg_;
    std::vector<Track> tracks_;
    int next_id_{1};

    static std::vector<double> iou_cost(const std::vector<Track*>& tracks, const std::vector<const Detection*>& dets) {
        std::vector<double> cost(tracks.size() * dets.size(), 1.0);
        for (size_t i = 0; i < tracks.size(); ++i) {
            const Box pb = tracks[i]->kf.box();
            for (size_t j = 0; j < dets.size(); ++j) {
                cost[i * dets.size() + j] = 1.0 - iou(pb, dets[j]->box);
            }
        }
        return cost;
    }

    bool out_of_image(const Box& b) const {
        if (cfg_.image_w <= 0 || cfg_.image_h <= 0) return false;
        return b.x2() < 0 || b.y2() < 0 || b.x > cfg_.image_w || b.y > cfg_.image_h;
    }

    std::vector<TrackOutput> emit(int frame_index, bool detections_ran) const {
        std::vector<TrackOutput> out;
        for (const auto& t : tracks_) {
            if (t.state != State::Confirmed) continue;
            TrackOutput o;
            o.frame = frame_index;
            o.id = t.id;
            o.box = t.kf.box();
            o.score = t.score;
            o.class_id = t.class_id;
            o.predicted = !(detections_ran && t.matched_this_frame);
            out.push_back(o);
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// This project's tracker.
//  - predict() over the real time gap between frames, then follow the camera to
//    where it looks now;
//  - first stage: confirmed + lost tracks vs high-score detections, cost =
//    (1-w)(1 - IoU * score) + w * appearance. Overlap alone decides whether a
//    pair is allowed; appearance only ranks the allowed ones;
//  - second stage: still-unmatched confirmed tracks vs low-score detections, IoU;
//  - third stage: tentative tracks vs leftover high detections, IoU;
//  - after a detection gap, IoU is taken on boxes grown by the track's
//    position uncertainty;
//  - misses count only on frames where the detector ran.
class BudgetedTracker final : public BaseTracker {
public:
    using BaseTracker::BaseTracker;
    std::string name() const override { return "budgeted"; }

    std::vector<TrackOutput> update(const FrameInfo& frame, const std::vector<Detection>* dets,
                                    const cv::Mat* image) override {
        const double elapsed = last_time_ < 0 ? 0.0 : (frame.timestamp_s - last_time_) * cfg_.fps;
        const double dt = step(elapsed);
        last_time_ = frame.timestamp_s;
        since_detection_ += elapsed;
        const View turn = frame.view.from(last_view_);
        last_view_ = frame.view;
        for (auto& t : tracks_) {
            t.kf.predict(dt);
            t.kf.change_view(turn);
            t.matched_this_frame = false;
        }

        if (dets == nullptr) {
            // Prediction-only frame: no evidence either way. Drop tracks that
            // predicted their way out of the picture; keep everything else.
            std::erase_if(tracks_, [&](const Track& t) { return out_of_image(t.kf.box()); });
            return emit(frame.index, false);
        }

        std::vector<const Detection*> high, low;
        for (const auto& d : *dets) {
            if (d.score >= cfg_.high_thresh) high.push_back(&d);
            else if (d.score >= cfg_.low_thresh) low.push_back(&d);
        }
        after_gap_ = since_detection_ > 1.5;
        const int missed = cfg_.age_through_gaps ? std::max(1, static_cast<int>(std::lround(since_detection_))) : 1;
        since_detection_ = 0;
        const bool use_app = cfg_.appearance_weight > 0 && image != nullptr;
        std::vector<std::vector<float>> high_feats;
        if (use_app) {
            high_feats.reserve(high.size());
            for (const auto* d : high) high_feats.push_back(appearance_feature(*image, d->box));
        }

        // Stage 1: established tracks vs high detections.
        std::vector<Track*> established;
        for (auto& t : tracks_) if (t.state != State::Tentative) established.push_back(&t);
        std::vector<double> cost(established.size() * high.size(), std::numeric_limits<double>::infinity());
        const double w = use_app ? cfg_.appearance_weight : 0.0;
        for (size_t i = 0; i < established.size(); ++i) {
            for (size_t j = 0; j < high.size(); ++j) {
                if (cfg_.gate_chi2 > 0 && established[i]->kf.gating_distance(high[j]->box) > cfg_.gate_chi2) continue;
                double c = 1.0 - overlap(*established[i], *high[j]);
                if (c >= cfg_.match_thresh) continue;
                if (use_app && !established[i]->feature.empty()) {
                    c = (1.0 - w) * c + w * appearance_distance(established[i]->feature, high_feats[j]);
                }
                cost[i * high.size() + j] = c;
            }
        }
        Assignment a1 = solve_assignment(cost, static_cast<int>(established.size()),
                                         static_cast<int>(high.size()), cfg_.match_thresh);
        std::vector<char> high_used(high.size(), 0);
        for (auto [r, c] : a1.matches) {
            mark_matched(*established[r], *high[c], use_app ? &high_feats[c] : nullptr);
            high_used[c] = 1;
        }

        // Stage 2: unmatched established tracks vs low detections, IoU only.
        // Lost tracks stay out: weak detections near a stale position are mostly
        // clutter.
        std::vector<Track*> left, lost;
        for (int r : a1.unmatched_rows) (established[r]->state == State::Lost ? lost : left).push_back(established[r]);
        if (!left.empty() && !low.empty()) {
            Assignment a2 = solve_assignment(overlap_cost(left, low, false), static_cast<int>(left.size()),
                                             static_cast<int>(low.size()), cfg_.second_match_thresh);
            for (auto [r, c] : a2.matches) {
                mark_matched(*left[r], *low[c], nullptr);
            }
            std::vector<Track*> still;
            for (int r : a2.unmatched_rows) still.push_back(left[r]);
            left.swap(still);
        }
        left.insert(left.end(), lost.begin(), lost.end());
        for (Track* t : left) {
            t->misses += missed;
            t->hits = 0;
            t->state = State::Lost;
        }

        // Stage 3: tentative tracks vs leftover high detections.
        std::vector<Track*> tentative;
        for (auto& t : tracks_) if (t.state == State::Tentative) tentative.push_back(&t);
        std::vector<const Detection*> high_left;
        std::vector<int> high_left_idx;
        for (size_t j = 0; j < high.size(); ++j) if (!high_used[j]) { high_left.push_back(high[j]); high_left_idx.push_back(static_cast<int>(j)); }
        std::vector<char> tent_matched(tentative.size(), 0);
        std::vector<int> unmatched_high = high_left_idx;
        if (!tentative.empty() && !high_left.empty()) {
            Assignment a3 = solve_assignment(overlap_cost(tentative, high_left), static_cast<int>(tentative.size()),
                                             static_cast<int>(high_left.size()), cfg_.tentative_match_thresh);
            unmatched_high.clear();
            for (auto [r, c] : a3.matches) {
                const int j = high_left_idx[c];
                mark_matched(*tentative[r], *high[j], use_app ? &high_feats[j] : nullptr);
                tent_matched[r] = 1;
            }
            for (int c : a3.unmatched_cols) unmatched_high.push_back(high_left_idx[c]);
        }
        for (size_t r = 0; r < tentative.size(); ++r) {
            if (!tent_matched[r]) tentative[r]->misses = cfg_.max_misses + 1;  // tentative dies on first miss
        }

        // Births.
        for (int j : unmatched_high) {
            if (high[j]->score < cfg_.new_track_thresh) continue;
            Track t;
            t.id = next_id_++;
            t.kf = KalmanBox(high[j]->box);
            t.hits = 1;
            t.score = high[j]->score;
            t.vote_class(high[j]->class_id);
            if (use_app) t.feature = high_feats[j];
            t.state = cfg_.n_init <= 1 ? State::Confirmed : State::Tentative;
            tracks_.push_back(std::move(t));
        }

        // Deaths.
        std::erase_if(tracks_, [&](const Track& t) {
            return t.misses > cfg_.max_misses || out_of_image(t.kf.box());
        });
        return emit(frame.index, true);
    }

    std::vector<TrackOutput> peek(const FrameInfo& frame) const override {
        std::vector<TrackOutput> out = emit(frame.index, false);
        const double dt = step(last_time_ < 0 ? 0.0 : (frame.timestamp_s - last_time_) * cfg_.fps);
        const View turn = frame.view.from(last_view_);
        size_t i = 0;
        for (const auto& t : tracks_) {
            if (t.state != State::Confirmed) continue;
            KalmanBox ahead = t.kf;
            ahead.predict(dt);
            ahead.change_view(turn);
            out[i++].box = ahead.box();
        }
        std::erase_if(out, [&](const TrackOutput& o) { return out_of_image(o.box); });
        return out;
    }

private:
    double last_time_{-1};
    View last_view_;
    double since_detection_{0};  // frame times since the detector last ran
    bool after_gap_{false};

    double step(double elapsed) const { return cfg_.real_time_step || elapsed <= 0 ? elapsed : 1.0; }

    double grown_iou(const Track& t, const Box& d) const {
        if (!after_gap_) return iou(t.kf.box(), d);
        const float mx = static_cast<float>(cfg_.uncertainty_margin * std::sqrt(t.kf.covariance()(0, 0)));
        const float my = static_cast<float>(cfg_.uncertainty_margin * std::sqrt(t.kf.covariance()(1, 1)));
        auto grow = [&](const Box& b) { return Box{b.x - mx, b.y - my, b.w + 2 * mx, b.h + 2 * my}; };
        return iou(grow(t.kf.box()), grow(d));
    }

    double overlap(const Track& t, const Detection& d) const {
        return grown_iou(t, d.box) * (cfg_.fuse_score ? d.score : 1.0);
    }

    std::vector<double> overlap_cost(const std::vector<Track*>& tracks, const std::vector<const Detection*>& dets,
                                     bool scored = true) const {
        std::vector<double> cost;
        cost.reserve(tracks.size() * dets.size());
        for (const Track* t : tracks) for (const Detection* d : dets) cost.push_back(1.0 - (scored ? overlap(*t, *d) : grown_iou(*t, d->box)));
        return cost;
    }

    void mark_matched(Track& t, const Detection& d, const std::vector<float>* feat) {
        t.kf.update(d.box);
        t.hits++;
        t.misses = 0;
        t.score = d.score;
        t.vote_class(d.class_id);
        t.matched_this_frame = true;
        if (feat) {
            if (t.feature.empty()) t.feature = *feat;
            else {
                double norm = 0;
                for (size_t i = 0; i < feat->size(); ++i) {
                    t.feature[i] = cfg_.appearance_momentum * t.feature[i] + (1 - cfg_.appearance_momentum) * (*feat)[i];
                    norm += static_cast<double>(t.feature[i]) * t.feature[i];
                }
                norm = std::sqrt(norm);
                if (norm > 0) for (float& v : t.feature) v = static_cast<float>(v / norm);
            }
        }
        if (t.state == State::Tentative && t.hits >= cfg_.n_init) t.state = State::Confirmed;
        else if (t.state == State::Lost) t.state = State::Confirmed;
    }
};

// ---------------------------------------------------------------------------
// ByteTrack (Zhang et al., ECCV 2022) at its published defaults, following the
// reference implementation: unit-step prediction, score fusion in the first and
// tentative associations, IoU-only second association for low scores, 30-frame
// buffer, duplicate removal, immediate activation on the first frame.
class ByteTracker final : public BaseTracker {
public:
    using BaseTracker::BaseTracker;
    std::string name() const override { return "bytetrack"; }

    std::vector<TrackOutput> update(const FrameInfo& frame, const std::vector<Detection>* dets,
                                    const cv::Mat* /*image*/) override {
        ++calls_;
        for (auto& t : tracks_) {
            if (t.state == State::Lost) t.kf.zero_height_velocity();
            if (t.state != State::Tentative) t.kf.predict(1.0);
            t.matched_this_frame = false;
        }
        static const std::vector<Detection> kNone;
        std::vector<const Detection*> high, low;
        for (const auto& d : dets ? *dets : kNone) {
            if (d.score > cfg_.high_thresh) high.push_back(&d);
            else if (d.score > cfg_.low_thresh && d.score < cfg_.high_thresh) low.push_back(&d);
        }

        // Established tracks vs high detections.
        std::vector<Track*> pool, tentative;
        for (auto& t : tracks_) (t.state == State::Tentative ? tentative : pool).push_back(&t);
        const Assignment a1 = assign(fused_cost(pool, high), pool.size(), high.size(), cfg_.match_thresh);
        for (auto [r, c] : a1.matches) match(*pool[r], *high[c]);

        // Tracks seen on the previous frame vs low detections.
        std::vector<Track*> left;
        for (int r : a1.unmatched_rows) if (pool[r]->state == State::Confirmed) left.push_back(pool[r]);
        const Assignment a2 = assign(iou_cost(left, low), left.size(), low.size(), cfg_.second_match_thresh);
        for (auto [r, c] : a2.matches) match(*left[r], *low[c]);
        for (int r : a2.unmatched_rows) left[r]->state = State::Lost;

        // Tentative tracks vs leftover high detections; one miss ends them.
        std::vector<const Detection*> rest;
        for (int c : a1.unmatched_cols) rest.push_back(high[c]);
        const Assignment a3 = assign(fused_cost(tentative, rest), tentative.size(), rest.size(), cfg_.tentative_match_thresh);
        for (auto [r, c] : a3.matches) match(*tentative[r], *rest[c]);
        std::vector<int> dead;
        for (int r : a3.unmatched_rows) dead.push_back(tentative[r]->id);

        std::erase_if(tracks_, [&](const Track& t) {
            return std::find(dead.begin(), dead.end(), t.id) != dead.end() ||
                   (t.state == State::Lost && calls_ - t.last_match > cfg_.max_misses);
        });
        for (int c : a3.unmatched_cols) {
            if (rest[c]->score < cfg_.new_track_thresh) continue;
            Track t;
            t.id = next_id_++;
            t.kf = KalmanBox(rest[c]->box);
            t.first_match = t.last_match = calls_;
            t.score = rest[c]->score;
            t.vote_class(rest[c]->class_id);
            t.state = calls_ == 1 ? State::Confirmed : State::Tentative;
            t.matched_this_frame = true;
            tracks_.push_back(std::move(t));
        }
        remove_duplicates();
        return emit(frame.index, true);
    }

    // ByteTrack has no notion of time between its calls: its last answer stands.
    std::vector<TrackOutput> peek(const FrameInfo& frame) const override { return emit(frame.index, false); }

private:
    int calls_{0};

    static Assignment assign(const std::vector<double>& cost, size_t rows, size_t cols, double limit) {
        return solve_assignment(cost, static_cast<int>(rows), static_cast<int>(cols), limit);
    }

    static std::vector<double> fused_cost(const std::vector<Track*>& tracks, const std::vector<const Detection*>& dets) {
        auto cost = iou_cost(tracks, dets);
        for (size_t i = 0; i < tracks.size(); ++i) {
            for (size_t j = 0; j < dets.size(); ++j) {
                double& c = cost[i * dets.size() + j];
                c = 1.0 - (1.0 - c) * dets[j]->score;
            }
        }
        return cost;
    }

    // A lost and an active track on nearly the same box: keep the older one.
    void remove_duplicates() {
        std::vector<int> drop;
        for (const auto& a : tracks_) {
            if (a.state != State::Confirmed) continue;
            for (const auto& b : tracks_) {
                if (b.state != State::Lost || iou(a.kf.box(), b.kf.box()) <= 0.85f) continue;
                const int age_a = a.last_match - a.first_match, age_b = b.last_match - b.first_match;
                drop.push_back(age_a > age_b ? b.id : a.id);
            }
        }
        std::erase_if(tracks_, [&](const Track& t) { return std::find(drop.begin(), drop.end(), t.id) != drop.end(); });
    }

    void match(Track& t, const Detection& d) {
        t.kf.update(d.box);
        t.last_match = calls_;
        t.score = d.score;
        t.vote_class(d.class_id);
        t.matched_this_frame = true;
        t.state = State::Confirmed;
    }
};

}  // namespace

std::unique_ptr<Tracker> make_tracker(const std::string& kind, TrackerConfig cfg) {
    if (kind == "budgeted") return std::make_unique<BudgetedTracker>(cfg);
    if (kind == "bytetrack") return std::make_unique<ByteTracker>(cfg);
    throw std::runtime_error("unknown tracker: " + kind);
}

}  // namespace atr
