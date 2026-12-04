// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "services/canary_monitor.hpp"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

#include "metrics/metrics.hpp"
#include "utils/logger.hpp"

namespace tt::services {

namespace {

const char* envValue(const char* name) {
  const char* value = std::getenv(name);
  return (value != nullptr && *value != '\0') ? value : nullptr;
}

// pydantic's bool parsing: 1/true/yes/on and 0/false/no/off, any case.
bool envBool(const char* name, bool fallback) {
  const char* raw = envValue(name);
  if (raw == nullptr) return fallback;
  std::string value(raw);
  std::transform(value.begin(), value.end(), value.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  if (value == "1" || value == "true" || value == "yes" || value == "on") {
    return true;
  }
  if (value == "0" || value == "false" || value == "no" || value == "off") {
    return false;
  }
  TT_LOG_WARN("[CanaryMonitor] Ignoring {}='{}' (not a boolean)", name, raw);
  return fallback;
}

double envDouble(const char* name, double fallback) {
  const char* raw = envValue(name);
  if (raw == nullptr) return fallback;
  char* end = nullptr;
  const double parsed = std::strtod(raw, &end);
  if (end == raw || *end != '\0') {
    TT_LOG_WARN("[CanaryMonitor] Ignoring {}='{}' (not a number)", name, raw);
    return fallback;
  }
  return parsed;
}

int envInt(const char* name, int fallback) {
  const char* raw = envValue(name);
  if (raw == nullptr) return fallback;
  char* end = nullptr;
  const long parsed = std::strtol(raw, &end, 10);
  if (end == raw || *end != '\0') {
    TT_LOG_WARN("[CanaryMonitor] Ignoring {}='{}' (not an integer)", name, raw);
    return fallback;
  }
  return static_cast<int>(parsed);
}

const std::vector<std::string>& allStateNames() {
  static const std::vector<std::string> names = {
      toString(CanaryState::Starting), toString(CanaryState::Healthy),
      toString(CanaryState::Probing), toString(CanaryState::Suspect),
      toString(CanaryState::Dead)};
  return names;
}

}  // namespace

const char* toString(CanaryState state) {
  switch (state) {
    case CanaryState::Starting:
      return "starting";
    case CanaryState::Healthy:
      return "healthy";
    case CanaryState::Probing:
      return "probing";
    case CanaryState::Suspect:
      return "suspect";
    case CanaryState::Dead:
      return "dead";
  }
  return "unknown";
}

CanaryConfig CanaryConfig::fromEnv() {
  CanaryConfig config;
  config.enabled = envBool("CANARY_ENABLED", config.enabled);
  config.gateReadiness = envBool("CANARY_GATE_READINESS", config.gateReadiness);
  config.waitSeconds = envDouble("CANARY_WAIT_SECONDS", config.waitSeconds);
  config.probeTimeoutSeconds =
      envDouble("CANARY_PROBE_TIMEOUT_SECONDS", config.probeTimeoutSeconds);
  config.tickSeconds = envDouble("CANARY_TICK_SECONDS", config.tickSeconds);
  // At least 1: with 0, severityState() would call every healthy tick DEAD.
  config.deadMisses =
      std::max(1, envInt("CANARY_DEAD_MISSES", config.deadMisses));
  config.startupGraceSeconds =
      envDouble("CANARY_STARTUP_GRACE_SECONDS", config.startupGraceSeconds);
  config.deepProbeEnabled =
      envBool("CANARY_DEEP_PROBE_ENABLED", config.deepProbeEnabled);
  config.deepEveryN = envInt("CANARY_DEEP_EVERY_N", config.deepEveryN);
  config.deepProbeTimeoutSeconds = envDouble(
      "CANARY_DEEP_PROBE_TIMEOUT_SECONDS", config.deepProbeTimeoutSeconds);
  return config;
}

CanaryMonitor::CanaryMonitor(CanaryConfig config, std::string modelType,
                             Hooks hooks)
    : canaryConfig(std::move(config)),
      modelType(std::move(modelType)),
      hooks(std::move(hooks)),
      lastActivity(Clock::now()) {}

CanaryMonitor::~CanaryMonitor() { stop(); }

void CanaryMonitor::start() {
  if (!canaryConfig.enabled) {
    TT_LOG_INFO("[CanaryMonitor] Canary monitor disabled; monitor not started");
    return;
  }
  std::lock_guard<std::mutex> lock(threadMutex);
  if (running) return;
  running = true;
  stopRequested = false;
  lastActivity = Clock::now();
  readySince.reset();
  setState(CanaryState::Starting);
  monitorThread = std::thread([this] {
    const auto tickEvery =
        std::chrono::duration<double>(std::max(0.05, canaryConfig.tickSeconds));
    std::unique_lock<std::mutex> lock(threadMutex);
    while (
        !threadCv.wait_for(lock, tickEvery, [this] { return stopRequested; })) {
      lock.unlock();
      tick();
      lock.lock();
    }
    TT_LOG_INFO("[CanaryMonitor] Canary monitor stopped");
  });
  TT_LOG_INFO("[CanaryMonitor] Canary monitor started (gate_readiness={})",
              canaryConfig.gateReadiness);
}

void CanaryMonitor::stop() {
  {
    std::lock_guard<std::mutex> lock(threadMutex);
    if (!running) return;
    running = false;
    stopRequested = true;
  }
  threadCv.notify_all();
  if (monitorThread.joinable()) monitorThread.join();
}

CanaryState CanaryMonitor::state() const {
  return currentState.load(std::memory_order_acquire);
}

bool CanaryMonitor::isAlive() const { return state() != CanaryState::Dead; }

CanaryStatus CanaryMonitor::status() const {
  CanaryStatus status;
  status.gateReadiness = canaryConfig.gateReadiness;
  if (!canaryConfig.enabled) {
    status.alive = true;
    status.state = "disabled";
    return status;
  }
  status.alive = isAlive();
  status.state = toString(state());
  return status;
}

// The Python monitor is started only after the first worker is ready, and its
// grace period counts from there. Here the thread starts with the service, so
// the grace period counts from the first tick that sees the service ready.
bool CanaryMonitor::inStartupGrace(Clock::time_point now) {
  if (!readySince) {
    readySince = now;
  }
  const double elapsed =
      std::chrono::duration<double>(now - *readySince).count();
  return elapsed < canaryConfig.startupGraceSeconds;
}

void CanaryMonitor::tick() {
  // Python stops the monitor loop when the scheduler is not ready. Here the
  // loop keeps running but does nothing, so a service that is still warming
  // up (or whose worker died) is never probed.
  if (hooks.isReady && !hooks.isReady()) {
    return;
  }
  const auto now = Clock::now();
  if (inStartupGrace(now)) {
    return;
  }
  // Busy = alive: a real request in flight resets the timer, so a healthy
  // service is never probed under load. In SUSPECT or DEAD only a request a
  // runner is working on counts: the in-flight count also holds requests that
  // only wait behind a wedged runner, which must not bring a dead service back
  // to HEALTHY. A probe queues behind a running job and would time out for as
  // long as the job runs, so a running job also stops the probes.
  if (isBusy(isSuspicious())) {
    onRealActivity();
    return;
  }
  const double idleFor =
      std::chrono::duration<double>(now - lastActivity).count();
  if (idleFor < canaryConfig.waitSeconds) {
    return;
  }
  probeOnce();
}

bool CanaryMonitor::isSuspicious() const {
  const CanaryState current = state();
  return current == CanaryState::Suspect || current == CanaryState::Dead;
}

bool CanaryMonitor::isBusy(bool suspicious) const {
  if (hooks.runningCount && hooks.runningCount() > 0) return true;
  return !suspicious && hooks.inFlightCount() > 0;
}

void CanaryMonitor::onRealActivity() {
  // A real request runs the whole model, so it proves both tiers at once.
  lastActivity = Clock::now();
  misses = {0, 0};
  if (state() != CanaryState::Healthy) {
    setState(CanaryState::Healthy);
  }
}

bool CanaryMonitor::shouldDeepProbe() const {
  // Most probes stay cheap for fast hang detection; every Nth one certifies
  // that the device can still compute.
  if (!canaryConfig.deepProbeEnabled) return false;
  const size_t everyN =
      static_cast<size_t>(std::max(1, canaryConfig.deepEveryN));
  return probeCount % everyN == 0;
}

void CanaryMonitor::probeOnce() {
  ++probeCount;
  const Tier tier = shouldDeepProbe() ? Deep : Shallow;
  const double timeoutSeconds = tier == Deep
                                    ? canaryConfig.deepProbeTimeoutSeconds
                                    : canaryConfig.probeTimeoutSeconds;
  const CanaryState before = state();
  const bool wasSuspicious = isSuspicious();
  // PROBING only replaces STARTING/HEALTHY. Python shows PROBING in every
  // state, and since its is_alive() is "state != DEAD", a DEAD model reads as
  // alive (and /health flips back to 200) for the length of every probe.
  // Here SUSPECT and DEAD stay visible while the next probe runs.
  if (before == CanaryState::Starting || before == CanaryState::Healthy) {
    setState(CanaryState::Probing);
  }
  const CanaryProbeResult result = hooks.probe(tier == Deep, timeoutSeconds);

  // A real request that arrived during the probe of a healthy service is
  // proof of liveness: do not count the probe either way. After SUSPECT or
  // DEAD a request that only waits proves nothing, but one a runner is working
  // on does (see tick()); otherwise the probe result counts.
  if (isBusy(wasSuspicious)) {
    onRealActivity();
    return;
  }
  switch (result.outcome) {
    case CanaryProbeOutcome::Skipped:
      // Queue full or service stopping: not a miss, and nothing was learned.
      setState(before);
      return;
    case CanaryProbeOutcome::Success:
      onProbeSuccess(tier, result.latencySeconds);
      return;
    case CanaryProbeOutcome::Miss:
      onProbeMiss(tier);
      return;
  }
}

CanaryState CanaryMonitor::severityState() const {
  // The worst tier decides: a passing shallow probe cannot hide a failing
  // deep streak.
  const int worst = std::max(misses[Shallow], misses[Deep]);
  if (worst >= canaryConfig.deadMisses) return CanaryState::Dead;
  if (worst > 0) return CanaryState::Suspect;
  return CanaryState::Healthy;
}

void CanaryMonitor::onProbeSuccess(Tier tier, double latencySeconds) {
  const bool wasDead = state() == CanaryState::Dead;
  misses[tier] = 0;
  lastActivity = Clock::now();
  setState(severityState());
  if (wasDead && state() != CanaryState::Dead) {
    TT_LOG_INFO("[CanaryMonitor] {} probe recovered, state now {}",
                tierLabel(tier), toString(state()));
  }
  tt::metrics::ServerMetrics::instance().onCanarySuccess(
      modelType, tierLabel(tier), latencySeconds);
}

void CanaryMonitor::onProbeMiss(Tier tier) {
  ++misses[tier];
  tt::metrics::ServerMetrics::instance().onCanaryMiss(modelType,
                                                      tierLabel(tier));
  const bool wasDead = state() == CanaryState::Dead;
  setState(severityState());
  if (state() == CanaryState::Dead && !wasDead) {
    TT_LOG_ERROR(
        "[CanaryMonitor] Model declared DEAD after {} consecutive {} misses",
        misses[tier], tierLabel(tier));
  } else if (state() == CanaryState::Suspect) {
    TT_LOG_WARN("[CanaryMonitor] Canary {} miss {}/{}", tierLabel(tier),
                misses[tier], canaryConfig.deadMisses);
  }
}

void CanaryMonitor::setState(CanaryState state) {
  currentState.store(state, std::memory_order_release);
  tt::metrics::ServerMetrics::instance().setCanaryState(
      modelType, toString(state), allStateNames());
}

const char* CanaryMonitor::tierLabel(Tier tier) {
  return tier == Deep ? "deep" : "shallow";
}

}  // namespace tt::services
