// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <functional>
#include <mutex>
#include <optional>
#include <string>
#include <thread>

namespace tt::services {

/** States of the canary monitor, the same as the Python CanaryState. */
enum class CanaryState { Starting, Healthy, Probing, Suspect, Dead };

const char* toString(CanaryState state);

/** Settings of the canary monitor. The environment variables and defaults are
 *  the ones of the Python server (config/settings.py, canary_*). */
struct CanaryConfig {
  bool enabled = true;                    // CANARY_ENABLED
  bool gateReadiness = false;             // CANARY_GATE_READINESS
  double waitSeconds = 5.0;               // CANARY_WAIT_SECONDS
  double probeTimeoutSeconds = 3.0;       // CANARY_PROBE_TIMEOUT_SECONDS
  double tickSeconds = 1.0;               // CANARY_TICK_SECONDS
  int deadMisses = 3;                     // CANARY_DEAD_MISSES
  double startupGraceSeconds = 30.0;      // CANARY_STARTUP_GRACE_SECONDS
  bool deepProbeEnabled = false;          // CANARY_DEEP_PROBE_ENABLED
  int deepEveryN = 3;                     // CANARY_DEEP_EVERY_N
  double deepProbeTimeoutSeconds = 60.0;  // CANARY_DEEP_PROBE_TIMEOUT_SECONDS

  static CanaryConfig fromEnv();
};

/** Outcome of one probe round trip. `Skipped` (queue full, service stopping)
 *  does not count as a miss. */
enum class CanaryProbeOutcome { Success, Miss, Skipped };

struct CanaryProbeResult {
  CanaryProbeOutcome outcome = CanaryProbeOutcome::Skipped;
  double latencySeconds = 0.0;
};

/** What /tt-liveness and /health need from the monitor. */
struct CanaryStatus {
  bool alive = true;
  std::string state;  // "disabled" when the monitor is off
  bool gateReadiness = false;
};

/**
 * Model-agnostic canary monitor, a port of
 * health_monitoring/canary_monitor.py.
 *
 * While no real request is in flight, it sends a synthetic probe through the
 * same task queue the requests use, and the worker answers it with the
 * runner's health check instead of running the model. Consecutive misses
 * (timeout, error, false) move the state HEALTHY -> SUSPECT -> DEAD. A real
 * request in flight keeps a healthy service from being probed. In SUSPECT or
 * DEAD it does not count (a request can be waiting behind a wedged runner);
 * only a request a runner has taken and is working on does, because a probe
 * queues behind it and would time out for as long as the job runs.
 *
 * Two tiers: a shallow probe proves the worker loop is alive; a deep probe
 * (every Nth probe, off by default) asks the runner to prove the device can
 * still compute. Misses are counted per tier, so a passing shallow probe never
 * hides a failing deep one.
 *
 * The monitor does not know about queues or workers: the service gives it
 * its hooks.
 */
class CanaryMonitor {
 public:
  struct Hooks {
    /** The service is warm and can take work. Probing waits until it is. */
    std::function<bool()> isReady;
    /** Real (non-probe) requests that are waiting for a result. */
    std::function<size_t()> inFlightCount;
    /** Send one probe and wait for its answer for at most `timeoutSeconds`. */
    std::function<CanaryProbeResult(bool deep, double timeoutSeconds)> probe;
    /** Real requests a runner has taken and is working on (not those that
     *  only wait). Optional: without it nothing counts as running. */
    std::function<size_t()> runningCount;
  };

  CanaryMonitor(CanaryConfig config, std::string modelType, Hooks hooks);
  ~CanaryMonitor();

  CanaryMonitor(const CanaryMonitor&) = delete;
  CanaryMonitor& operator=(const CanaryMonitor&) = delete;

  /** Start the monitor thread (no-op when disabled or already running). */
  void start();
  /** Stop and join the monitor thread. */
  void stop();

  /** One iteration of the monitor loop. The thread calls it every
   *  `tickSeconds`; tests call it directly. */
  void tick();

  CanaryState state() const;
  /** False only in DEAD. Whether that gates readiness is `gateReadiness`. */
  bool isAlive() const;
  CanaryStatus status() const;
  const CanaryConfig& config() const { return canaryConfig; }

 private:
  enum Tier : size_t { Shallow = 0, Deep = 1 };
  using Clock = std::chrono::steady_clock;

  bool inStartupGrace(Clock::time_point now);
  bool isSuspicious() const;
  /** A real request proves the service alive. `suspicious`: the state is
   *  SUSPECT or DEAD, where only a request a runner is working on counts. */
  bool isBusy(bool suspicious) const;
  void onRealActivity();
  bool shouldDeepProbe() const;
  void probeOnce();
  void onProbeSuccess(Tier tier, double latencySeconds);
  void onProbeMiss(Tier tier);
  CanaryState severityState() const;
  void setState(CanaryState state);
  static const char* tierLabel(Tier tier);

  CanaryConfig canaryConfig;
  std::string modelType;
  Hooks hooks;

  // Written only by the monitor thread (or by the test calling tick()); the
  // state is atomic because the HTTP threads read it.
  std::atomic<CanaryState> currentState{CanaryState::Starting};
  std::array<int, 2> misses{0, 0};
  Clock::time_point lastActivity;
  std::optional<Clock::time_point> readySince;
  size_t probeCount = 0;

  std::thread monitorThread;
  std::mutex threadMutex;
  std::condition_variable threadCv;
  bool stopRequested = false;
  bool running = false;
};

}  // namespace tt::services
