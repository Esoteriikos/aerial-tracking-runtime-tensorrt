#pragma once
// Per-frame latency budget. Decides, before the detector runs, whether it can
// finish by the frame's deadline, and records every decision.
#include <string>

namespace atr {

struct BudgetConfig {
    double budget_ms{0};        // 0 = unbounded: always detect
    // Never let more than this many frames pass without a detection, even if
    // the budget will be missed. Prevents a detector slower than the budget
    // from being skipped forever.
    int max_skip{10};
    double ewma_alpha{0.2};     // weight of the newest detector timing
    double overhead_ms{1.0};    // tracker + I/O allowance on top of detection
};

struct BudgetDecision {
    bool run_detector{true};
    std::string reason;         // "unbounded", "fits", "no_estimate", "late_arrival", "estimate_exceeds_slack", "forced_max_skip"
    double slack_ms{0};         // deadline - now at decision time
    double estimate_ms{0};      // predicted detector cost
};

class BudgetScheduler {
public:
    explicit BudgetScheduler(BudgetConfig cfg) : cfg_(cfg) {}

    // `now_ms` and `arrival_ms` on the same clock.
    BudgetDecision decide(double now_ms, double arrival_ms);
    // Report the measured detector time of the frame just processed.
    void observe_detection(double measured_ms);
    void observe_skip() { ++frames_since_detect_; }
    double estimate_ms() const { return estimate_ms_; }
    int frames_since_detect() const { return frames_since_detect_; }

private:
    BudgetConfig cfg_;
    double estimate_ms_{-1};
    int frames_since_detect_{0};
};

}  // namespace atr
