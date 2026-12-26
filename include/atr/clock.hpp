#pragma once
// Time for the frame loop: the wall clock live, a virtual clock for replay.

namespace atr {

class RunClock {
public:
    virtual ~RunClock() = default;
    virtual double now_ms() const = 0;
    virtual void wait_until(double ms) = 0;
    // Charge `ms` of work that did not take wall time (recorded detections).
    virtual void charge(double ms) = 0;
};

class WallClock final : public RunClock {
public:
    WallClock();
    double now_ms() const override;
    void wait_until(double ms) override;
    void charge(double) override {}

private:
    double origin_ms_;
};

// Moves only when told to, so a run is a pure function of its inputs.
class VirtualClock final : public RunClock {
public:
    double now_ms() const override { return now_; }
    void wait_until(double ms) override { if (ms > now_) now_ = ms; }
    void charge(double ms) override { now_ += ms; }

private:
    double now_{0};
};

}  // namespace atr
