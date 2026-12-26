#include <catch2/catch_test_macros.hpp>
#include <catch2/matchers/catch_matchers_floating_point.hpp>

#include "atr/types.hpp"
#include "atr/yolo.hpp"

using namespace atr;
using Catch::Matchers::WithinAbs;

TEST_CASE("iou of identical, disjoint and half-overlapping boxes") {
    Box a{0, 0, 10, 10};
    REQUIRE_THAT(iou(a, a), WithinAbs(1.0, 1e-6));
    REQUIRE_THAT(iou(a, Box{20, 20, 5, 5}), WithinAbs(0.0, 1e-6));
    REQUIRE_THAT(iou(a, Box{5, 0, 10, 10}), WithinAbs(50.0 / 150.0, 1e-6));
    REQUIRE_THAT(ioa(Box{0, 0, 10, 10}, Box{5, 0, 20, 20}), WithinAbs(0.5, 1e-6));
}

TEST_CASE("nms keeps the highest score per overlapping cluster, per class") {
    std::vector<Detection> dets{
        {{0, 0, 10, 10}, 0.9f, 0},
        {{1, 1, 10, 10}, 0.8f, 0},   // overlaps first, same class -> removed
        {{1, 1, 10, 10}, 0.7f, 1},   // overlaps but other class -> kept
        {{50, 50, 10, 10}, 0.5f, 0}, // far away -> kept
    };
    auto kept = nms(dets, 0.5f);
    REQUIRE(kept.size() == 3);
    REQUIRE(kept[0].score == 0.9f);
    REQUIRE(kept[1].class_id == 1);
    REQUIRE(kept[2].score == 0.5f);
}

TEST_CASE("letterbox geometry maps back to image coordinates") {
    cv::Mat img(300, 600, CV_8UC3, cv::Scalar(0, 0, 255));
    std::vector<float> chw;
    Letterbox lb = letterbox_chw(img, 320, 320, chw);
    REQUIRE(chw.size() == 3u * 320 * 320);
    REQUIRE_THAT(lb.scale, WithinAbs(320.0 / 600.0, 1e-6));
    REQUIRE_THAT(lb.pad_x, WithinAbs(0.0, 1e-6));
    REQUIRE(lb.pad_y > 70.0f);
    REQUIRE(lb.pad_y < 90.0f);
    // The red image becomes R=1 in the first plane at the centre pixel.
    const size_t plane = 320 * 320;
    const size_t centre = 160 * 320 + 160;
    REQUIRE_THAT(chw[centre], WithinAbs(1.0, 1e-6));
    REQUIRE_THAT(chw[2 * plane + centre], WithinAbs(0.0, 1e-6));

    // One anchor in network coordinates decodes to the right image box.
    const int nc = 2, na = 1;
    float data[(4 + nc) * na] = {160.0f, 160.0f, 32.0f, 16.0f, 0.1f, 0.9f};
    auto dets = decode_yolov8(data, nc, na, lb, img.cols, img.rows, 0.25f);
    REQUIRE(dets.size() == 1);
    REQUIRE(dets[0].class_id == 1);
    REQUIRE_THAT(dets[0].box.cx(), WithinAbs(300.0, 1e-3));
    REQUIRE_THAT(dets[0].box.w, WithinAbs(60.0, 1e-3));
    REQUIRE_THAT(dets[0].box.h, WithinAbs(30.0, 1e-3));

    // The same box written as fractions of the network size.
    float fractions[(4 + nc) * na] = {0.5f, 0.5f, 0.1f, 0.05f, 0.1f, 0.9f};
    auto same = decode_yolov8(fractions, nc, na, lb, img.cols, img.rows, 0.25f);
    REQUIRE(same.size() == 1);
    REQUIRE_THAT(same[0].box.x, WithinAbs(dets[0].box.x, 1e-3));
    REQUIRE_THAT(same[0].box.y, WithinAbs(dets[0].box.y, 1e-3));
    REQUIRE_THAT(same[0].box.h, WithinAbs(dets[0].box.h, 1e-3));
}
