#include <catch2/catch_test_macros.hpp>

#include <cmath>
#include <set>

#include "atr/tracker.hpp"

using namespace atr;

namespace {
// Two objects moving right at different speeds, far apart.
std::vector<Detection> scene(int t) {
    return {
        {{10.0f + 4 * t, 100, 30, 30}, 0.9f, 3},
        {{10.0f + 2 * t, 400, 30, 30}, 0.9f, 0},
    };
}
TrackerConfig cfg() {
    TrackerConfig c;
    c.appearance_weight = 0;  // no image in these tests
    c.image_w = 2000; c.image_h = 1000;
    return c;
}
FrameInfo at(int t) {
    FrameInfo f;
    f.index = t;
    f.timestamp_s = (t - 1) / 30.0;
    return f;
}
}  // namespace

TEST_CASE("budgeted tracker assigns stable ids and reports confirmed tracks") {
    auto tr = make_tracker("budgeted", cfg());
    std::set<int> ids;
    for (int t = 1; t <= 10; ++t) {
        auto d = scene(t);
        auto out = tr->update(at(t), &d, nullptr);
        if (t >= 2) REQUIRE(out.size() == 2);
        for (auto& o : out) ids.insert(o.id);
    }
    REQUIRE(ids.size() == 2);
}

TEST_CASE("budgeted tracker keeps identity through a run of prediction-only frames") {
    auto tr = make_tracker("budgeted", cfg());
    int id_fast = -1;
    for (int t = 1; t <= 5; ++t) {
        auto d = scene(t);
        auto out = tr->update(at(t), &d, nullptr);
        for (auto& o : out) if (o.class_id == 3) id_fast = o.id;
    }
    REQUIRE(id_fast > 0);
    // Detector skipped for frames 6..12.
    for (int t = 6; t <= 12; ++t) {
        auto out = tr->update(at(t), nullptr, nullptr);
        REQUIRE(out.size() == 2);
        for (auto& o : out) REQUIRE(o.predicted);
    }
    // Detections return at t=13; the fast object has moved 8 * 4 = 32 px.
    auto d = scene(13);
    auto out = tr->update(at(13), &d, nullptr);
    REQUIRE(out.size() == 2);
    for (auto& o : out) {
        REQUIRE_FALSE(o.predicted);
        if (o.class_id == 3) REQUIRE(o.id == id_fast);
    }
}

TEST_CASE("budgeted tracker keeps identity across a gap in frame numbers") {
    auto tr = make_tracker("budgeted", cfg());
    int id_fast = -1;
    for (int t = 1; t <= 5; ++t) {
        auto d = scene(t);
        for (auto& o : tr->update(at(t), &d, nullptr)) if (o.class_id == 3) id_fast = o.id;
    }
    // Frames 6..10 were dropped before reaching the tracker.
    auto d = scene(11);
    auto out = tr->update(at(11), &d, nullptr);
    REQUIRE(out.size() == 2);
    for (auto& o : out) if (o.class_id == 3) REQUIRE(o.id == id_fast);
}

TEST_CASE("tracks die after max_misses detection frames without a match") {
    auto c = cfg();
    c.max_misses = 3;
    auto tr = make_tracker("budgeted", c);
    for (int t = 1; t <= 5; ++t) { auto d = scene(t); tr->update(at(t), &d, nullptr); }
    REQUIRE(tr->num_confirmed() == 2);
    std::vector<Detection> none;
    for (int t = 6; t <= 9; ++t) tr->update(at(t), &none, nullptr);
    REQUIRE(tr->num_confirmed() == 0);
}

TEST_CASE("prediction-only frames do not count as misses") {
    auto c = cfg();
    c.max_misses = 3;
    auto tr = make_tracker("budgeted", c);
    for (int t = 1; t <= 5; ++t) { auto d = scene(t); tr->update(at(t), &d, nullptr); }
    for (int t = 6; t <= 20; ++t) tr->update(at(t), nullptr, nullptr);
    REQUIRE(tr->num_confirmed() == 2);
}

TEST_CASE("bytetrack baseline tracks the same scene with stable ids") {
    auto tr = make_tracker("bytetrack", cfg());
    std::set<int> ids;
    for (int t = 1; t <= 10; ++t) {
        auto d = scene(t);
        for (auto& o : tr->update(at(t), &d, nullptr)) ids.insert(o.id);
    }
    REQUIRE(ids.size() == 2);
    REQUIRE(tr->name() == "bytetrack");
}

TEST_CASE("low-score detections rescue an existing track but never start one") {
    auto tr = make_tracker("budgeted", cfg());
    for (int t = 1; t <= 5; ++t) { auto d = scene(t); tr->update(at(t), &d, nullptr); }
    std::vector<Detection> low = scene(6);
    for (auto& d : low) d.score = 0.3f;
    low.push_back({{900, 900, 30, 30}, 0.3f, 0});
    auto out = tr->update(at(6), &low, nullptr);
    REQUIRE(out.size() == 2);
    for (auto& o : out) REQUIRE_FALSE(o.predicted);
    REQUIRE(tr->num_confirmed() == 2);
}

TEST_CASE("bytetrack fuses the score into the first association") {
    // IoU 0.75 passes the 0.8 cost gate on its own; times score 0.55 it is
    // still above 0.2, while IoU 0.33 with the same score is not.
    auto run = [](float shift) {
        auto tr = make_tracker("bytetrack", cfg());
        std::vector<Detection> a{{{100, 100, 40, 40}, 0.9f, 3}};
        tr->update(at(1), &a, nullptr);
        std::vector<Detection> b{{{100 + shift, 100, 40, 40}, 0.55f, 3}};
        auto out = tr->update(at(2), &b, nullptr);
        return !out.empty();
    };
    REQUIRE(run(5.7f));
    REQUIRE_FALSE(run(20.0f));
}

TEST_CASE("prediction uses timestamps, so a late frame is predicted further") {
    auto tr = make_tracker("budgeted", cfg());
    for (int t = 1; t <= 10; ++t) { auto d = scene(t); tr->update(at(t), &d, nullptr); }
    FrameInfo late = at(11);
    late.timestamp_s += 2 / 30.0;  // three frame times after frame 10
    for (auto& o : tr->update(late, nullptr, nullptr)) {
        if (o.class_id == 3) {
            REQUIRE(o.box.x > 10 + 4 * 12.5f);
            REQUIRE(o.box.x < 10 + 4 * 13.5f);
        }
    }
}

TEST_CASE("unknown tracker name is rejected") { REQUIRE_THROWS(make_tracker("sort", cfg())); }

TEST_CASE("a small object is followed when it moves further than its width between detections") {
    // 20 px wide, 3 px per frame, detected every 10th frame.
    auto ids = [](double margin) {
        auto c = cfg();
        c.uncertainty_margin = margin;
        auto tr = make_tracker("budgeted", c);
        std::set<int> seen;
        for (int t = 1; t <= 61; ++t) {
            std::vector<Detection> d{{{100 + 3.0f * t, 200, 20, 40}, 0.9f, 0}};
            for (auto& o : tr->update(at(t), t % 10 == 1 ? &d : nullptr, nullptr)) seen.insert(o.id);
        }
        return seen.size();
    };
    REQUIRE(ids(1.0) == 1);
    REQUIRE(ids(0.0) == 0);  // plain IoU never confirms the track
}

TEST_CASE("with one step per call a track falls behind across dropped frames") {
    // 4 px per frame; frames 11 to 18 never arrive.
    auto x_at_19 = [](bool real_time_step) {
        auto c = cfg();
        c.real_time_step = real_time_step;
        auto tr = make_tracker("budgeted", c);
        for (int t = 1; t <= 10; ++t) { auto d = scene(t); tr->update(at(t), &d, nullptr); }
        for (const auto& o : tr->peek(at(19))) if (o.class_id == 3) return o.box.x;
        return -1.0f;
    };
    REQUIRE(std::abs(x_at_19(true) - (10 + 4 * 19)) < 4);
    REQUIRE(x_at_19(false) < 10 + 4 * 12);
}

TEST_CASE("ageing through gaps ends tracks that the detector never had a chance to see") {
    auto alive = [](bool age_through_gaps) {
        auto c = cfg();
        c.max_misses = 10;
        c.age_through_gaps = age_through_gaps;
        auto tr = make_tracker("budgeted", c);
        for (int t = 1; t <= 5; ++t) { auto d = scene(t); tr->update(at(t), &d, nullptr); }
        // The first detection after 15 missing frames overlooks both objects.
        const std::vector<Detection> none;
        tr->update(at(21), &none, nullptr);
        auto d = scene(22);
        return tr->update(at(22), &d, nullptr).size();
    };
    REQUIRE(alive(false) == 2);
    REQUIRE(alive(true) == 0);
}
