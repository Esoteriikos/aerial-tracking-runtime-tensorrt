#include "atr/camera_motion.hpp"

#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video/tracking.hpp>

namespace atr {

View CameraMotion::advance(const cv::Mat& image_bgr) {
    const double shrink = std::min(1.0, static_cast<double>(cfg_.width) / image_bgr.cols);
    cv::Mat small, grey;
    cv::resize(image_bgr, small, {}, shrink, shrink, cv::INTER_LINEAR);
    cv::cvtColor(small, grey, cv::COLOR_BGR2GRAY);

    inliers_ = 0;
    if (!last_.empty() && last_.size() == grey.size() && static_cast<int>(corners_.size()) >= cfg_.min_inliers) {
        std::vector<cv::Point2f> moved;
        std::vector<uchar> found;
        std::vector<float> error;
        cv::calcOpticalFlowPyrLK(last_, grey, corners_, moved, found, error, {21, 21}, 3);
        std::vector<cv::Point2f> now, before;
        for (size_t i = 0; i < found.size(); ++i) {
            if (found[i]) { now.push_back(moved[i]); before.push_back(corners_[i]); }
        }
        if (static_cast<int>(now.size()) >= cfg_.min_inliers) {
            std::vector<uchar> agrees;
            const cv::Mat m = cv::estimateAffinePartial2D(now, before, agrees, cv::RANSAC, 1.5, 500, 0.99);
            const int n = cv::countNonZero(agrees);
            if (!m.empty() && n >= cfg_.min_inliers) {
                inliers_ = n;
                View step;
                step.a = m.at<double>(0, 0);
                step.b = m.at<double>(1, 0);
                step.tx = m.at<double>(0, 2) / shrink;
                step.ty = m.at<double>(1, 2) / shrink;
                view_ = view_.after(step);
            }
        }
    }
    cv::goodFeaturesToTrack(grey, corners_, cfg_.max_corners, 0.01, 8);
    last_ = grey;
    return view_;
}

}  // namespace atr
