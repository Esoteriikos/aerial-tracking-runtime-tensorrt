#pragma once
// YOLOv8-style pre- and post-processing, independent of the inference backend.
#include <vector>

#include <opencv2/core.hpp>

#include "atr/types.hpp"

namespace atr {

struct Letterbox {
    float scale{1};   // image was multiplied by this
    float pad_x{0};   // left padding in network pixels
    float pad_y{0};   // top padding in network pixels
    int net_w{0};     // network input size
    int net_h{0};
};

// Resize `img` to fit inside net_w x net_h keeping aspect, pad with grey,
// return CHW float32 in [0,1] (RGB) in `out` and the geometry used.
Letterbox letterbox_chw(const cv::Mat& img_bgr, int net_w, int net_h, std::vector<float>& out);

// Decode a YOLOv8 head output laid out as [4 + num_classes, num_anchors]
// (cx, cy, w, h, then class scores). Exporters write boxes either in network
// pixels or as fractions of the network size; anchors cover the whole input, so
// the largest cx tells which. Boxes are mapped back
// to image coordinates with `lb` and clipped to img_w x img_h.
std::vector<Detection> decode_yolov8(const float* data, int num_classes, int num_anchors,
                                     const Letterbox& lb, int img_w, int img_h,
                                     float score_thresh);

// Greedy non-maximum suppression per class. Returns the kept detections,
// sorted by score descending.
std::vector<Detection> nms(std::vector<Detection> dets, float iou_thresh);

}  // namespace atr
