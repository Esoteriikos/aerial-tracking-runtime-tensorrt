#include "atr/scheduler.hpp"

namespace atr {

BudgetDecision BudgetScheduler::decide(double now_ms, double arrival_ms) {
    BudgetDecision d;
    d.estimate_ms = estimate_ms_;
    if (cfg_.budget_ms <= 0) {
        d.run_detector = true;
        d.reason = "unbounded";
        return d;
    }
    const double deadline = arrival_ms + cfg_.budget_ms;
    d.slack_ms = deadline - now_ms;
    if (frames_since_detect_ >= cfg_.max_skip) {
        d.run_detector = true;
        d.reason = "forced_max_skip";
        return d;
    }
    if (estimate_ms_ < 0) {
        d.run_detector = true;
        d.reason = "no_estimate";
        return d;
    }
    if (d.slack_ms <= 0) {
        d.run_detector = false;
        d.reason = "late_arrival";
        return d;
    }
    if (estimate_ms_ + cfg_.overhead_ms > d.slack_ms) {
        d.run_detector = false;
        d.reason = "estimate_exceeds_slack";
        return d;
    }
    d.run_detector = true;
    d.reason = "fits";
    return d;
}

void BudgetScheduler::observe_detection(double measured_ms) {
    if (estimate_ms_ < 0) estimate_ms_ = measured_ms;
    else estimate_ms_ = (1 - cfg_.ewma_alpha) * estimate_ms_ + cfg_.ewma_alpha * measured_ms;
    frames_since_detect_ = 0;
}

}  // namespace atr
