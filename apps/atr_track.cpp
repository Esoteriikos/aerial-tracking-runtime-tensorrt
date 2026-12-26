// Track a sequence live: frames arrive at the sequence's frame rate, the
// detector runs on the GPU, and each frame has a deadline.
#include <chrono>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>

#include <opencv2/imgcodecs.hpp>

#include "atr/backend.hpp"
#include "options.hpp"

namespace {

// Decodes frames ahead of time on one thread, holding at most `depth` images.
class Prefetcher {
public:
    Prefetcher(const std::vector<atr::FrameInfo>& frames, size_t depth) : depth_(depth) {
        worker_ = std::jthread([this, &frames](std::stop_token stop) {
            for (const auto& f : frames) {
                cv::Mat image = cv::imread(f.path);
                std::unique_lock lock(m_);
                if (!room_.wait(lock, stop, [&] { return queue_.size() < depth_; })) return;
                queue_.push(std::move(image));
                ready_.notify_one();
            }
        });
    }
    cv::Mat next(const std::string& path) {
        std::unique_lock lock(m_);
        ready_.wait(lock, [&] { return !queue_.empty(); });
        cv::Mat image = std::move(queue_.front());
        queue_.pop();
        room_.notify_one();
        if (image.empty()) throw std::runtime_error("cannot read " + path);
        return image;
    }
    void wait_full(size_t n) {
        std::unique_lock lock(m_);
        ready_.wait(lock, [&] { return queue_.size() >= std::min(n, depth_); });
    }

private:
    size_t depth_;
    std::mutex m_;
    std::condition_variable_any room_, ready_;
    std::queue<cv::Mat> queue_;
    std::jthread worker_;  // last member: stops before the queue is destroyed
};

}  // namespace

int main(int argc, char** argv) try {
    app::Options o;
    atr::BackendOptions bo;
    std::string backend_name = "tensorrt";
    std::string record;
    bool preload = false;
    auto h = app::common_handlers(o);
    h["--model"] = [&](const std::string& v) { bo.model_path = v; };
    h["--backend"] = [&](const std::string& v) { backend_name = v; };
    h["--device"] = [&](const std::string& v) { bo.device = std::stoi(v); };
    h["--score-thresh"] = [&](const std::string& v) { bo.score_thresh = std::stof(v); };
    h["--preload"] = [&](const std::string& v) { preload = std::stoi(v) != 0; };
    h["--record"] = [&](const std::string& v) { record = v; };
    const std::string help = std::string("atr_track --seq DIR --model FILE [options]\n") +
        "  --model FILE            .engine for tensorrt, .onnx for onnxruntime\n"
        "  --backend NAME          tensorrt (default) or onnxruntime\n"
        "  --device N              CUDA device (default 0)\n"
        "  --score-thresh S        drop detections below S (default 0.1)\n"
        "  --preload 0|1           decode all images first, for frame rates above the decoder's (default 0)\n"
        "  --record FILE           also write detections and detector times for atr_replay\n" + app::kCommonHelp;
    app::parse(argc, argv, h, help);
    if (o.seq.empty() || bo.model_path.empty()) { std::cerr << help; return 2; }
    if (!record.empty() && o.budget.budget_ms > 0) {
        throw std::runtime_error("--record needs every frame detected; use it without --budget-ms");
    }

    auto frames = atr::list_sequence(o.seq);
    if (frames.empty()) throw std::runtime_error("no frames in " + o.seq);
    if (o.max_frames > 0 && frames.size() > static_cast<size_t>(o.max_frames)) frames.resize(o.max_frames);
    const auto schedule = atr::make_schedule(frames, o.replay);

    auto backend = atr::make_backend(backend_name, bo);
    const cv::Mat first = cv::imread(frames.front().path);
    if (first.empty()) throw std::runtime_error("cannot read " + frames.front().path);
    o.track.image_w = first.cols;
    o.track.image_h = first.rows;
    // The first runs allocate memory and pick kernels; keep them out of the
    // timings and out of the scheduler's estimate.
    for (int i = 0; i < 10; ++i) backend->detect(first);

    std::ofstream rec;
    if (!record.empty()) {
        rec.open(record);
        if (!rec) throw std::runtime_error("cannot write " + record);
    }
    auto tracker = atr::make_tracker(o.tracker, o.track);
    app::RunOutput output(o.out);
    atr::RunHooks hooks;
    output.attach(hooks);
    std::unique_ptr<app::PreloadedImages> images;
    std::unique_ptr<Prefetcher> prefetch;
    if (preload) {
        images = std::make_unique<app::PreloadedImages>(schedule);
        hooks.image = [&](const atr::FrameInfo& f) { return images->at(f); };
    } else {
        prefetch = std::make_unique<Prefetcher>(schedule, 16);
        prefetch->wait_full(std::min<size_t>(8, schedule.size()));
        hooks.image = [&](const atr::FrameInfo& f) { return prefetch->next(f.path); };
    }
    atr::CameraMotion camera;
    if (o.follow_camera()) {
        hooks.view = [&](const atr::FrameInfo&, const cv::Mat& image) { return camera.advance(image); };
    }
    hooks.detect = [&](const atr::FrameInfo& f, const cv::Mat& image) {
        const auto t0 = std::chrono::steady_clock::now();
        atr::FrameDetections d;
        d.dets = backend->detect(image);
        d.detect_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        if (rec.is_open()) rec << atr::recording_line(f.index, d) << '\n';
        return d;
    };
    atr::WallClock clock;
    atr::RunCounts counts;
    if (o.beside()) {
        atr::ThreadedDetector worker(hooks.detect, clock);
        counts = atr::run_sequence_beside(schedule, o.budget, o.late(), o.classes, 0.0, *tracker, clock, worker, hooks);
    } else {
        counts = atr::run_sequence(schedule, o.budget, o.classes, 0.0, *tracker, clock, hooks);
    }
    output.finish(o, frames.size(), schedule.size(), counts, {
        {"mode", "live"}, {"backend", backend->name()}, {"model", bo.model_path},
        {"network_input", {backend->input_width(), backend->input_height()}}});
    return 0;
} catch (const std::exception& e) {
    std::cerr << "atr_track: " << e.what() << "\n";
    return 1;
}
