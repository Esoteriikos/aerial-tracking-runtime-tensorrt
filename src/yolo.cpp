#include "atr/yolo.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace atr {

Letterbox letterbox_chw(const cv::Mat& img_bgr, int net_w, int net_h, std::vector<float>& out) {
    Letterbox lb;
    lb.net_w = net_w;
    lb.net_h = net_h;
    lb.scale = std::min(static_cast<float>(net_w) / img_bgr.cols,
                        static_cast<float>(net_h) / img_bgr.rows);
    const int new_w = static_cast<int>(std::round(img_bgr.cols * lb.scale));
    const int new_h = static_cast<int>(std::round(img_bgr.rows * lb.scale));
    lb.pad_x = (net_w - new_w) * 0.5f;
    lb.pad_y = (net_h - new_h) * 0.5f;

    cv::Mat resized;
    cv::resize(img_bgr, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    const int top = static_cast<int>(std::round(lb.pad_y - 0.1f));
    const int left = static_cast<int>(std::round(lb.pad_x - 0.1f));
    cv::Mat canvas(net_h, net_w, CV_8UC3, cv::Scalar(114, 114, 114));
    resized.copyTo(canvas(cv::Rect(left, top, new_w, new_h)));
    lb.pad_x = static_cast<float>(left);
    lb.pad_y = static_cast<float>(top);

    cv::Mat rgb;
    cv::cvtColor(canvas, rgb, cv::COLOR_BGR2RGB);
    out.resize(static_cast<size_t>(3) * net_w * net_h);
    const size_t plane = static_cast<size_t>(net_w) * net_h;
    for (int y = 0; y < net_h; ++y) {
        const uchar* row = rgb.ptr<uchar>(y);
        for (int x = 0; x < net_w; ++x) {
            const size_t i = static_cast<size_t>(y) * net_w + x;
            out[i] = row[3 * x] / 255.0f;
            out[plane + i] = row[3 * x + 1] / 255.0f;
            out[2 * plane + i] = row[3 * x + 2] / 255.0f;
        }
    }
    return lb;
}

std::vector<Detection> decode_yolov8(const float* data, int num_classes, int num_anchors,
                                     const Letterbox& lb, int img_w, int img_h,
                                     float score_thresh) {
    std::vector<Detection> dets;
    const float inv = 1.0f / lb.scale;
    const bool fractions = num_anchors > 0 && *std::max_element(data, data + num_anchors) <= 2.0f;
    const float kx = fractions ? static_cast<float>(lb.net_w) : 1.0f;
    const float ky = fractions ? static_cast<float>(lb.net_h) : 1.0f;
    for (int a = 0; a < num_anchors; ++a) {
        int best = -1;
        float best_score = score_thresh;
        for (int c = 0; c < num_classes; ++c) {
            const float s = data[static_cast<size_t>(4 + c) * num_anchors + a];
            if (s > best_score) {
                best_score = s;
                best = c;
            }
        }
        if (best < 0) continue;
        const float cx = kx * data[a];
        const float cy = ky * data[static_cast<size_t>(num_anchors) + a];
        const float w = kx * data[2 * static_cast<size_t>(num_anchors) + a];
        const float h = ky * data[3 * static_cast<size_t>(num_anchors) + a];
        Box b;
        b.x = (cx - w * 0.5f - lb.pad_x) * inv;
        b.y = (cy - h * 0.5f - lb.pad_y) * inv;
        b.w = w * inv;
        b.h = h * inv;
        // clip
        const float x1 = std::clamp(b.x, 0.0f, static_cast<float>(img_w));
        const float y1 = std::clamp(b.y, 0.0f, static_cast<float>(img_h));
        const float x2 = std::clamp(b.x2(), 0.0f, static_cast<float>(img_w));
        const float y2 = std::clamp(b.y2(), 0.0f, static_cast<float>(img_h));
        b = Box{x1, y1, x2 - x1, y2 - y1};
        if (b.w <= 0 || b.h <= 0) continue;
        dets.push_back(Detection{b, best_score, best});
    }
    return dets;
}

std::vector<Detection> nms(std::vector<Detection> dets, float iou_thresh) {
    std::sort(dets.begin(), dets.end(),
              [](const Detection& a, const Detection& b) { return a.score > b.score; });
    std::vector<Detection> kept;
    std::vector<bool> removed(dets.size(), false);
    for (size_t i = 0; i < dets.size(); ++i) {
        if (removed[i]) continue;
        kept.push_back(dets[i]);
        for (size_t j = i + 1; j < dets.size(); ++j) {
            if (removed[j] || dets[j].class_id != dets[i].class_id) continue;
            if (iou(dets[i].box, dets[j].box) > iou_thresh) removed[j] = true;
        }
    }
    return kept;
}

}  // namespace atr
