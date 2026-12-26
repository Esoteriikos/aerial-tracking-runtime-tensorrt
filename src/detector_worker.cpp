#include "atr/detector_worker.hpp"

#include <algorithm>
#include <chrono>

namespace atr {

ThreadedDetector::ThreadedDetector(DetectFn detect, const RunClock& clock)
    : detect_(std::move(detect)), clock_(clock), thread_([this](std::stop_token stop) { loop(stop); }) {}

ThreadedDetector::~ThreadedDetector() = default;

void ThreadedDetector::loop(std::stop_token stop) {
    while (true) {
        DetectionJob job;
        {
            std::unique_lock lock(m_);
            if (!wake_.wait(lock, stop, [&] { return waiting_.has_value(); })) return;
            job = std::move(*waiting_);
            waiting_.reset();
            running_frame_ = job.frame.index;
            running_since_ = clock_.now_ms();
        }
        DetectionResult result{job.frame, job.image, {}};
        std::exception_ptr error;
        try {
            result.found = detect_(job.frame, job.image);
        } catch (...) {
            error = std::current_exception();
        }
        {
            std::lock_guard lock(m_);
            running_frame_ = -1;
            if (error) error_ = error;
            else done_.push_back(std::move(result));
        }
        ready_.notify_all();
        if (error) return;
    }
}

void ThreadedDetector::offer(DetectionJob job) {
    {
        std::lock_guard lock(m_);
        waiting_ = std::move(job);
    }
    wake_.notify_one();
}

std::optional<double> ThreadedDetector::busy_since_ms() {
    std::lock_guard lock(m_);
    if (running_frame_ < 0) return std::nullopt;
    return running_since_;
}

void ThreadedDetector::wait(int frame, double until_ms) {
    std::unique_lock lock(m_);
    const auto left = std::chrono::duration<double, std::milli>(until_ms - clock_.now_ms());
    ready_.wait_for(lock, left, [&] {
        return error_ || std::any_of(done_.begin(), done_.end(),
                                     [&](const DetectionResult& r) { return r.frame.index == frame; });
    });
}

std::vector<DetectionResult> ThreadedDetector::take() {
    std::lock_guard lock(m_);
    if (error_) std::rethrow_exception(error_);
    std::vector<DetectionResult> out(std::make_move_iterator(done_.begin()), std::make_move_iterator(done_.end()));
    done_.clear();
    return out;
}

void RecordedDetector::start(DetectionJob job, double at_ms) {
    Running r;
    r.result.found = recorded_(job.frame, job.image);
    r.result.frame = std::move(job.frame);
    r.result.image = std::move(job.image);
    r.start_ms = at_ms;
    r.end_ms = at_ms + r.result.found.detect_ms;
    running_ = std::move(r);
}

void RecordedDetector::settle() {
    while (running_ && running_->end_ms <= clock_.now_ms()) {
        const double end = running_->end_ms;
        done_.push_back(std::move(running_->result));
        running_.reset();
        if (waiting_) {
            DetectionJob next = std::move(*waiting_);
            waiting_.reset();
            start(std::move(next), end);
        }
    }
}

void RecordedDetector::offer(DetectionJob job) {
    settle();
    if (running_) waiting_ = std::move(job);
    else start(std::move(job), clock_.now_ms());
}

std::optional<double> RecordedDetector::busy_since_ms() {
    settle();
    if (!running_) return std::nullopt;
    return running_->start_ms;
}

void RecordedDetector::wait(int frame, double until_ms) {
    settle();
    auto ready = [&] {
        return std::any_of(done_.begin(), done_.end(), [&](const DetectionResult& r) { return r.frame.index == frame; });
    };
    while (!ready() && running_ && running_->end_ms <= until_ms) {
        clock_.wait_until(running_->end_ms);
        settle();
    }
    if (!ready()) clock_.wait_until(until_ms);
    settle();
}

std::vector<DetectionResult> RecordedDetector::take() {
    settle();
    return std::exchange(done_, {});
}

}  // namespace atr
