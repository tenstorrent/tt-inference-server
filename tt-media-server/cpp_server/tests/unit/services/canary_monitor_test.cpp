// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

// Unit tests of the canary monitor, ported from the Python
// tests/test_canary_monitor.py. The monitor's tick() is driven directly with a
// fake probe hook; no service, queue or worker is involved.

#include "services/canary_monitor.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <optional>
#include <thread>
#include <utility>
#include <vector>

namespace {

using tt::services::CanaryConfig;
using tt::services::CanaryMonitor;
using tt::services::CanaryProbeOutcome;
using tt::services::CanaryProbeResult;
using tt::services::CanaryState;

struct ProbeCall {
  bool deep;
  double timeoutSeconds;
};

/** Fake service: the outcome of the next probe(s), the in-flight count and
 *  readiness are set by the test; every probe call is recorded. */
struct FakeService {
  CanaryProbeOutcome outcome = CanaryProbeOutcome::Miss;
  // Outcome for deep probes when set; otherwise `outcome` applies to both.
  std::optional<CanaryProbeOutcome> deepOutcome;
  size_t inFlight = 0;
  // Requests a runner has taken (a subset of `inFlight`).
  size_t running = 0;
  bool ready = true;
  // A real request lands while the probe is in flight.
  bool requestArrivesDuringProbe = false;
  // ... and a runner takes it before the probe ends.
  bool runningArrivesDuringProbe = false;
  std::vector<ProbeCall> calls;

  CanaryMonitor::Hooks hooks() {
    return CanaryMonitor::Hooks{
        [this] { return ready; }, [this] { return inFlight; },
        [this](bool deep, double timeoutSeconds) {
          calls.push_back({deep, timeoutSeconds});
          if (requestArrivesDuringProbe) inFlight = 1;
          if (runningArrivesDuringProbe) running = 1;
          const auto result = (deep && deepOutcome) ? *deepOutcome : outcome;
          return CanaryProbeResult{result, 0.01};
        },
        [this] { return running; }};
  }
};

// Grace and idle dwell off, so every tick() probes.
CanaryConfig fastConfig() {
  CanaryConfig config;
  config.waitSeconds = 0.0;
  config.startupGraceSeconds = 0.0;
  config.probeTimeoutSeconds = 0.05;
  config.deepProbeTimeoutSeconds = 0.5;
  config.deadMisses = 3;
  config.deepEveryN = 3;
  return config;
}

TEST(CanaryMonitorTest, DefaultsMatchPythonSettings) {
  const CanaryConfig config;
  EXPECT_TRUE(config.enabled);
  EXPECT_FALSE(config.gateReadiness);
  EXPECT_DOUBLE_EQ(config.waitSeconds, 5.0);
  EXPECT_DOUBLE_EQ(config.probeTimeoutSeconds, 3.0);
  EXPECT_DOUBLE_EQ(config.tickSeconds, 1.0);
  EXPECT_EQ(config.deadMisses, 3);
  EXPECT_DOUBLE_EQ(config.startupGraceSeconds, 30.0);
  EXPECT_FALSE(config.deepProbeEnabled);
  EXPECT_EQ(config.deepEveryN, 3);
  EXPECT_DOUBLE_EQ(config.deepProbeTimeoutSeconds, 60.0);
}

TEST(CanaryMonitorTest, ConfigReadsPythonEnvironmentVariables) {
  ::setenv("CANARY_ENABLED", "false", 1);
  ::setenv("CANARY_GATE_READINESS", "1", 1);
  ::setenv("CANARY_DEAD_MISSES", "7", 1);
  ::setenv("CANARY_PROBE_TIMEOUT_SECONDS", "1.5", 1);
  ::setenv("CANARY_DEEP_EVERY_N", "not-a-number", 1);
  const CanaryConfig config = CanaryConfig::fromEnv();
  ::unsetenv("CANARY_ENABLED");
  ::unsetenv("CANARY_GATE_READINESS");
  ::unsetenv("CANARY_DEAD_MISSES");
  ::unsetenv("CANARY_PROBE_TIMEOUT_SECONDS");
  ::unsetenv("CANARY_DEEP_EVERY_N");
  EXPECT_FALSE(config.enabled);
  EXPECT_TRUE(config.gateReadiness);
  EXPECT_EQ(config.deadMisses, 7);
  EXPECT_DOUBLE_EQ(config.probeTimeoutSeconds, 1.5);
  EXPECT_EQ(config.deepEveryN, 3);  // invalid value keeps the default
}

TEST(CanaryMonitorTest, DeadMissesIsAtLeastOne) {
  ::setenv("CANARY_DEAD_MISSES", "0", 1);
  const CanaryConfig config = CanaryConfig::fromEnv();
  ::unsetenv("CANARY_DEAD_MISSES");
  EXPECT_EQ(config.deadMisses, 1);

  FakeService service;
  service.outcome = CanaryProbeOutcome::Success;
  CanaryConfig fast = fastConfig();
  fast.deadMisses = config.deadMisses;
  CanaryMonitor monitor(fast, "test", service.hooks());
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

TEST(CanaryMonitorTest, IdleMissesGoSuspectThenDead) {
  FakeService service;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Suspect);
  EXPECT_TRUE(monitor.isAlive());
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Suspect);
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Dead);
  EXPECT_FALSE(monitor.isAlive());
  EXPECT_EQ(service.calls.size(), 3U);
}

TEST(CanaryMonitorTest, SuccessKeepsHealthy) {
  FakeService service;
  service.outcome = CanaryProbeOutcome::Success;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  monitor.tick();
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

TEST(CanaryMonitorTest, RecoversFromDeadOnSuccess) {
  FakeService service;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  for (int i = 0; i < 3; ++i) monitor.tick();
  ASSERT_EQ(monitor.state(), CanaryState::Dead);
  service.outcome = CanaryProbeOutcome::Success;
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

TEST(CanaryMonitorTest, BusyHealthyServiceIsNotProbed) {
  FakeService service;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  service.inFlight = 1;
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
  EXPECT_TRUE(service.calls.empty());
}

TEST(CanaryMonitorTest, QueuedRequestsDoNotReviveAWedgedService) {
  FakeService service;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  monitor.tick();
  ASSERT_EQ(monitor.state(), CanaryState::Suspect);
  // Clients keep submitting while the runner is wedged: the requests count as
  // in flight, but only a probe answer may clear the suspicion.
  service.inFlight = 3;
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Suspect);
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Dead);
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Dead);
  EXPECT_EQ(service.calls.size(), 4U);
  service.outcome = CanaryProbeOutcome::Success;
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

TEST(CanaryMonitorTest, LongRunningJobDoesNotKillASuspectService) {
  FakeService service;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  monitor.tick();  // one transient miss
  ASSERT_EQ(monitor.state(), CanaryState::Suspect);
  ASSERT_EQ(service.calls.size(), 1U);
  // A client starts a long job: the runner has taken it. A probe would queue
  // behind it and time out, so the service must not be probed and not die.
  service.inFlight = 1;
  service.running = 1;
  for (int i = 0; i < 10; ++i) {
    monitor.tick();
    EXPECT_EQ(monitor.state(), CanaryState::Healthy);
  }
  EXPECT_EQ(service.calls.size(), 1U);
}

TEST(CanaryMonitorTest, JobTakenByARunnerClearsSuspicionOfADeadService) {
  FakeService service;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  monitor.tick();
  monitor.tick();
  monitor.tick();
  ASSERT_EQ(monitor.state(), CanaryState::Dead);
  // The runner took a task, so it is alive again.
  service.inFlight = 1;
  service.running = 1;
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

TEST(CanaryMonitorTest, JobTakenDuringAProbeOfASuspectServiceIsNotAMiss) {
  FakeService service;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  monitor.tick();
  ASSERT_EQ(monitor.state(), CanaryState::Suspect);
  // The probe of a suspect service times out because the runner took a job
  // meanwhile: that is no miss.
  service.requestArrivesDuringProbe = true;
  service.runningArrivesDuringProbe = true;
  monitor.tick();
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

TEST(CanaryMonitorTest, ActivityResetsIdleTimer) {
  FakeService service;
  CanaryConfig config = fastConfig();
  config.waitSeconds = 1000.0;
  CanaryMonitor monitor(config, "test", service.hooks());
  service.inFlight = 1;
  monitor.tick();
  service.inFlight = 0;
  monitor.tick();  // idle again, but not for waitSeconds yet
  EXPECT_TRUE(service.calls.empty());
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

TEST(CanaryMonitorTest, RequestArrivingDuringProbeIsNotAMiss) {
  FakeService service;
  service.requestArrivesDuringProbe = true;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  monitor.tick();
  EXPECT_EQ(service.calls.size(), 1U);
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

TEST(CanaryMonitorTest, SkippedProbeIsNotAMiss) {
  FakeService service;
  service.outcome = CanaryProbeOutcome::Skipped;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  for (int i = 0; i < 5; ++i) monitor.tick();
  EXPECT_EQ(service.calls.size(), 5U);
  EXPECT_NE(monitor.state(), CanaryState::Suspect);
  EXPECT_NE(monitor.state(), CanaryState::Dead);
}

TEST(CanaryMonitorTest, StartupGraceBlocksProbe) {
  FakeService service;
  CanaryConfig config = fastConfig();
  config.startupGraceSeconds = 1000.0;
  CanaryMonitor monitor(config, "test", service.hooks());
  monitor.tick();
  EXPECT_TRUE(service.calls.empty());
}

TEST(CanaryMonitorTest, NotReadyServiceIsNeverProbed) {
  FakeService service;
  service.ready = false;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  monitor.tick();
  monitor.tick();
  EXPECT_TRUE(service.calls.empty());
  EXPECT_EQ(monitor.state(), CanaryState::Starting);
}

TEST(CanaryMonitorTest, DeepProbeDisabledByDefault) {
  FakeService service;
  service.outcome = CanaryProbeOutcome::Success;
  CanaryMonitor monitor(fastConfig(), "test", service.hooks());
  for (int i = 0; i < 6; ++i) monitor.tick();
  for (const auto& call : service.calls) EXPECT_FALSE(call.deep);
}

TEST(CanaryMonitorTest, DeepProbeEveryNthWithItsOwnTimeout) {
  FakeService service;
  service.outcome = CanaryProbeOutcome::Success;
  CanaryConfig config = fastConfig();
  config.deepProbeEnabled = true;
  CanaryMonitor monitor(config, "test", service.hooks());
  for (int i = 0; i < 6; ++i) monitor.tick();
  ASSERT_EQ(service.calls.size(), 6U);
  // Probe counts 1..6: deep on 3 and 6.
  const std::vector<bool> expected = {false, false, true, false, false, true};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(service.calls[i].deep, expected[i]) << "probe " << i + 1;
    EXPECT_DOUBLE_EQ(service.calls[i].timeoutSeconds, expected[i] ? 0.5 : 0.05);
  }
}

TEST(CanaryMonitorTest, ShallowSuccessDoesNotClearDeepMisses) {
  FakeService service;
  service.outcome = CanaryProbeOutcome::Success;
  service.deepOutcome = CanaryProbeOutcome::Miss;
  CanaryConfig config = fastConfig();
  config.deepProbeEnabled = true;
  config.deepEveryN = 2;
  config.deadMisses = 2;
  CanaryMonitor monitor(config, "test", service.hooks());
  monitor.tick();  // 1 shallow ok
  monitor.tick();  // 2 deep miss
  EXPECT_EQ(monitor.state(), CanaryState::Suspect);
  monitor.tick();  // 3 shallow ok: still suspect
  EXPECT_EQ(monitor.state(), CanaryState::Suspect);
  monitor.tick();  // 4 deep miss: dead
  EXPECT_EQ(monitor.state(), CanaryState::Dead);
  monitor.tick();  // 5 shallow ok: still dead
  EXPECT_EQ(monitor.state(), CanaryState::Dead);
  service.deepOutcome = CanaryProbeOutcome::Success;
  monitor.tick();  // 6 deep ok: recovered
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

TEST(CanaryMonitorTest, DeadStaysDeadWhileTheNextProbeRuns) {
  // Python shows PROBING during every probe, so a DEAD model reads as alive
  // until the probe ends. Here SUSPECT/DEAD stay visible during the probe.
  CanaryMonitor* self = nullptr;
  std::vector<CanaryState> seenDuringProbe;
  CanaryMonitor monitor(
      fastConfig(), "test",
      CanaryMonitor::Hooks{[] { return true; }, [] { return size_t{0}; },
                           [&](bool, double) {
                             seenDuringProbe.push_back(self->state());
                             return CanaryProbeResult{CanaryProbeOutcome::Miss,
                                                      0.0};
                           }});
  self = &monitor;
  for (int i = 0; i < 4; ++i) monitor.tick();
  const std::vector<CanaryState> expected = {
      CanaryState::Probing, CanaryState::Suspect, CanaryState::Suspect,
      CanaryState::Dead};
  EXPECT_EQ(seenDuringProbe, expected);
  EXPECT_FALSE(monitor.isAlive());
}

TEST(CanaryMonitorTest, StatusReportsDisabledMonitor) {
  FakeService service;
  CanaryConfig config = fastConfig();
  config.enabled = false;
  CanaryMonitor monitor(config, "test", service.hooks());
  monitor.start();
  const auto status = monitor.status();
  EXPECT_TRUE(status.alive);
  EXPECT_EQ(status.state, "disabled");
}

TEST(CanaryMonitorTest, ThreadTicksUntilStopped) {
  std::atomic<int> probes{0};
  CanaryConfig config = fastConfig();
  config.tickSeconds = 0.05;
  CanaryMonitor monitor(
      config, "test",
      CanaryMonitor::Hooks{[] { return true; }, [] { return size_t{0}; },
                           [&probes](bool, double) {
                             ++probes;
                             return CanaryProbeResult{
                                 CanaryProbeOutcome::Success, 0.0};
                           }});
  monitor.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  monitor.stop();
  const int afterStop = probes.load();
  EXPECT_GE(afterStop, 2);
  std::this_thread::sleep_for(std::chrono::milliseconds(150));
  EXPECT_EQ(probes.load(), afterStop);
  EXPECT_EQ(monitor.state(), CanaryState::Healthy);
}

}  // namespace
