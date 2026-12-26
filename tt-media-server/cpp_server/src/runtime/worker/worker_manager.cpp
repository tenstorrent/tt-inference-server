// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "runtime/worker/worker_manager.hpp"

#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <optional>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>

#include "config/settings.hpp"
#include "ipc/boost/boost_cancel_queue.hpp"
#include "ipc/boost/boost_result_queue.hpp"
#include "ipc/boost/boost_task_queue.hpp"
#include "ipc/boost/boost_warmup_signal_queue.hpp"
#include "ipc/tts_ipc.hpp"
#include "utils/logger.hpp"
#include "utils/tts_main_fence.hpp"

namespace {

[[noreturn]] void execWorkerProcessHelper(
    size_t workerId,
    const std::unordered_map<std::string, std::string>& envVars) {
  // Request SIGTERM when the parent (main server) process dies so that workers
  // do not become orphaned under PID 1 if the main process crashes.  This
  // survives execv, so it only needs to be set once here in the child.
  prctl(PR_SET_PDEATHSIG, SIGTERM);

  for (const auto& [key, value] : envVars) {
    setenv(key.c_str(), value.c_str(), 1);
  }
  char exePath[PATH_MAX];
  ssize_t n = readlink("/proc/self/exe", exePath, sizeof(exePath) - 1);
  if (n <= 0) {
    perror("readlink /proc/self/exe");
    _exit(1);
  }
  exePath[n] = '\0';
  char idBuf[16];
  std::snprintf(idBuf, sizeof(idBuf), "%zu", workerId);
  char* execArgv[] = {exePath, const_cast<char*>("--worker"), idBuf, nullptr};
  execv(exePath, execArgv);
  perror("execv");
  _exit(1);
}

}  // namespace

namespace tt::worker {

namespace {

void configureLlmQueues(WorkerConfig& cfg, int workerId) {
  cfg.task_queue = std::make_shared<tt::ipc::boost::TaskQueue>(
      tt::config::ttTaskQueueName());
  cfg.result_queue = std::make_shared<tt::ipc::boost::ResultQueue>(
      std::string(tt::config::ttResultQueueName()) + std::to_string(workerId));
  cfg.cancel_queue = std::make_shared<tt::ipc::boost::CancelQueue>(
      std::string(tt::config::ttCancelQueueName()) + std::to_string(workerId));
}

void configureTtsQueues(WorkerConfig& cfg, int workerId) {
  tt::ipc::tts::TtsQueueNames names;
  cfg.task_queue =
      std::make_shared<tt::ipc::tts::TtsTaskQueue>(names.taskQueue);
  cfg.result_queue = std::make_shared<tt::ipc::tts::TtsAudioChunkQueue>(
      names.audioQueuePrefix + std::to_string(workerId));
  cfg.cancel_queue = std::make_shared<tt::ipc::boost::CancelQueue>(
      names.cancelQueuePrefix + std::to_string(workerId));
}

}  // namespace

WorkerManager::WorkerManager(size_t numWorkers) : workerCount{numWorkers} {
  if (workerCount < 1) {
    throw std::invalid_argument(
        "WorkerManager requires at least 1 worker. "
        "Set DEVICE_IDS with at least one bracket pair, "
        "e.g. DEVICE_IDS=\"(0)\"");
  }
}

WorkerManager::~WorkerManager() { stop(); }

void WorkerManager::start() {
  startWarmupListener();
  startWorkers();
  startLivenessChecker();
}

void WorkerManager::stop() {
  stopLivenessChecker();
  stopWarmupListener();
  stopProcesses();
}

void WorkerManager::stopWarmupListener() {
  if (warmupQueue) {
    warmupQueue->remove();
    warmupQueue.reset();
  }
  if (warmupListenerThread.joinable()) {
    warmupListenerThread.join();
  }
  {
    std::lock_guard<std::mutex> lock(warmedMutex);
    warmedWorkerIds.clear();
  }
  ready = false;
}

void WorkerManager::stopProcesses() {
  for (auto& w : workers) {
    w->stop();
  }
  workers.clear();
}

bool WorkerManager::isWorkerWarmed(int workerId) const {
  std::lock_guard<std::mutex> lock(warmedMutex);
  return warmedWorkerIds.count(workerId) != 0;
}

std::vector<WorkerInfo> WorkerManager::getWorkerInfo() const {
  std::vector<WorkerInfo> out;
  out.reserve(workers.size());
  for (const auto& w : workers) {
    WorkerInfo info;
    info.worker_id = std::to_string(w->worker_id);
    info.pid = w->pid;
    info.is_alive = w->is_alive;
    // Worker is ready only if it's warmed up and the process is still alive
    info.is_ready = w->is_alive && isWorkerWarmed(w->worker_id);
    out.push_back(std::move(info));
  }
  return out;
}

SingleProcessWorker* WorkerManager::worker(size_t idx) {
  return workers[idx].get();
}

bool WorkerManager::checkWorkerAlive(size_t workerIdx) {
  auto* w = workers[workerIdx].get();
  auto result = pollProcessLiveness(w->pid, w->is_alive, workerIdx);
  if (result.transitionedToDead) {
    WorkerDeathCallback callback;
    {
      std::lock_guard<std::mutex> lock(deathCallbackMutex);
      callback = deathCallback;
    }
    if (callback) {
      try {
        callback(workerIdx, w->pid);
      } catch (const std::exception& e) {
        TT_LOG_ERROR("[WorkerManager] Worker death callback threw: {}",
                     e.what());
      } catch (...) {
        TT_LOG_ERROR(
            "[WorkerManager] Worker death callback threw a non-std exception");
      }
    }
  }
  return result.stillAlive;
}

void WorkerManager::setWorkerDeathCallback(WorkerDeathCallback callback) {
  std::lock_guard<std::mutex> lock(deathCallbackMutex);
  deathCallback = std::move(callback);
}

void WorkerManager::restartWorker(size_t workerIdx) {
  TT_LOG_WARN("[WorkerManager] Restarting crashed worker {}", workerIdx);
  auto cfg = makeWorkerConfig(static_cast<int>(workerIdx));
  workers[workerIdx] = std::make_unique<SingleProcessWorker>(cfg);
  auto& w = workers[workerIdx];
  pid_t pid = startWorker(*w);
  TT_LOG_INFO("[WorkerManager] Restarted worker {} with PID {}", workerIdx,
              pid);
}

WorkerConfig WorkerManager::makeWorkerConfig(int workerId) {
  WorkerConfig cfg;
  cfg.env_vars["TT_WORKER_ID"] = std::to_string(workerId);
  cfg.env_vars["TT_VISIBLE_DEVICES"] =
      tt::config::visibleDevicesForWorker(workerId);
  if (tt::config::isTtsService()) {
    configureTtsQueues(cfg, workerId);
  } else if (!tt::config::isImageService()) {
    configureLlmQueues(cfg, workerId);
  }
  cfg.worker_id = workerId;
  cfg.runner_config =
      tt::config::workerRunnerConfig(static_cast<size_t>(workerId));
  return cfg;
}

pid_t WorkerManager::startWorker(SingleProcessWorker& worker) {
  pid_t pid = fork();
  if (pid < 0) {
    throw std::runtime_error("Failed to fork worker process");
  }
  if (pid == 0) {
    setpgid(0, 0);
    execWorkerProcessHelper(static_cast<size_t>(worker.worker_id),
                            worker.cfg.env_vars);
  }
  setpgid(pid, pid);
  worker.pid = pid;
  return pid;
}

void WorkerManager::startWorkers() {
  for (size_t i = 0; i < workerCount; ++i) {
    auto cfg = makeWorkerConfig(static_cast<int>(i));
    workers.push_back(std::make_unique<SingleProcessWorker>(cfg));
    pid_t pid = startWorker(*workers[i]);
    TT_LOG_INFO("[WorkerManager] Spawned worker {} with PID {}", i, pid);
  }
}

void WorkerManager::startWarmupListener() {
  warmupQueue = std::make_unique<tt::ipc::boost::WarmupSignalQueue>(
      tt::config::ttWarmupSignalsQueueName(), workerCount);
  warmupReceived = false;
  warmupListenerThread = std::thread([this]() {
    try {
      for (size_t i = 0; i < workerCount; ++i) {
        int workerId = warmupQueue->receive();
        TT_LOG_INFO("[WorkerManager] Worker {} warmed up", workerId);
        {
          std::lock_guard<std::mutex> lock(warmedMutex);
          warmedWorkerIds.insert(workerId);
        }
        if (i == 0) {
          ready = true;
          warmupReceived = true;
          warmupCv.notify_all();
        }
      }
    } catch (const std::exception& e) {
      TT_LOG_WARN("[WorkerManager] Warmup listener failed: {} (shutdown?)",
                  e.what());
    } catch (...) {
      TT_LOG_WARN("[WorkerManager] Warmup listener failed: unknown exception");
    }
  });
}

void WorkerManager::startLivenessChecker() {
  livenessCheckerShouldStop = false;
  livenessCheckerThread = std::thread([this]() {
    TT_LOG_INFO("[WorkerManager] Liveness checker thread started");
    // TTS: keep this process off the cores of the workers' pinned hot
    // threads (the main process half of TTS_CPU_FENCE), re-applied each pass.
    std::optional<tt::utils::tts_fence::MainFence> fence;
    if (tt::config::isTtsService() &&
        tt::utils::tts_fence::MainFence::enabledFromEnv()) {
      fence.emplace();
    }
    while (!livenessCheckerShouldStop.load()) {
      // Wait 5 seconds, but wake up if stop is requested
      for (int i = 0; i < 50 && !livenessCheckerShouldStop.load(); ++i) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
      }

      if (livenessCheckerShouldStop.load()) {
        break;
      }

      // Check all workers
      for (size_t i = 0; i < workers.size(); ++i) {
        bool alive = checkWorkerAlive(i);
        if (!alive) {
          TT_LOG_ERROR(
              "[WorkerManager] Liveness check: Worker {} is dead (PID {})", i,
              workers[i]->pid);
        }
      }
      if (fence) {
        std::vector<pid_t> pids;
        for (const auto& w : workers) {
          if (w->pid > 0) {
            pids.push_back(w->pid);
          }
        }
        const std::string line = fence->tick(pids);
        if (!line.empty()) {
          TT_LOG_INFO("{}", line);
        }
      }
    }
    TT_LOG_INFO("[WorkerManager] Liveness checker thread stopped");
  });
}

void WorkerManager::stopLivenessChecker() {
  livenessCheckerShouldStop = true;
  if (livenessCheckerThread.joinable()) {
    livenessCheckerThread.join();
  }
}

WorkerConfig makeWorkerConfigForProcess(int workerId) {
  WorkerConfig cfg;
  cfg.env_vars["TT_WORKER_ID"] = std::to_string(workerId);
  cfg.env_vars["TT_VISIBLE_DEVICES"] =
      tt::config::visibleDevicesForWorker(workerId);
  if (tt::config::isTtsService()) {
    configureTtsQueues(cfg, workerId);
  } else if (!tt::config::isImageService()) {
    configureLlmQueues(cfg, workerId);
  }
  cfg.worker_id = workerId;
  cfg.runner_config =
      tt::config::workerRunnerConfig(static_cast<size_t>(workerId));
  return cfg;
}

}  // namespace tt::worker
