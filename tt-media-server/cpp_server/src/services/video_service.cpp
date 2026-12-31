// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "services/video_service.hpp"

#include <dlfcn.h>
#include <json/json.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>

#include "config/defaults.hpp"
#include "config/settings.hpp"
#include "domain/video/ltx_generations.hpp"
#include "domain/video/video_deployment.hpp"
#include "metrics/metrics.hpp"
#include "runtime/runners/runner_registry.hpp"
#include "runtime/runners/video_device_runner.hpp"
#include "runtime/runners/video_python_env.hpp"
#include "utils/logger.hpp"
#include "utils/video_faststart.hpp"

namespace tt::services {

namespace {

/** The stage times of a finished ok video as metric samples (see
 *  VideoStageTimings); a failed task or an untimed one adds nothing. */
void recordVideoStages(const domain::video::VideoResponse& response) {
  if (!response.error.empty() || !response.stages) return;
  // In-process timings skip VideoStageTimings::fromJson, so check them here.
  using domain::video::VideoStageTimings;
  tt::metrics::ServerMetrics::instance().onVideoStages(
      response.stages->device, response.stages->resolution,
      VideoStageTimings::validSeconds(response.stages->denoiseSeconds),
      VideoStageTimings::validSeconds(response.stages->vaeSeconds));
}

void writeJsonFile(const std::filesystem::path& path, const Json::Value& json) {
  Json::StreamWriterBuilder builder;
  builder["indentation"] = "";
  std::ofstream output(path, std::ios::trunc);
  if (!output) {
    throw std::runtime_error("failed to open media IPC payload file: " +
                             path.string());
  }
  output << Json::writeString(builder, json);
}

Json::Value readJsonFile(const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("failed to open media IPC response file: " +
                             path.string());
  }
  Json::CharReaderBuilder builder;
  Json::Value json;
  std::string errors;
  if (!Json::parseFromStream(builder, input, &json, &errors)) {
    throw std::runtime_error("failed to parse media IPC response file: " +
                             errors);
  }
  return json;
}

domain::video::VideoResponse responseFromJson(uint32_t taskId,
                                              const Json::Value& json) {
  domain::video::VideoResponse response(taskId);
  if (json.isMember("video_path") && json["video_path"].isString()) {
    response.videoPath = json["video_path"].asString();
  }
  if (json.isMember("generation_time") && json["generation_time"].isNumeric()) {
    response.generationTimeSeconds = json["generation_time"].asDouble();
  }
  if (json.isMember("stages")) {
    response.stages =
        domain::video::VideoStageTimings::fromJson(json["stages"]);
  }
  if (json.isMember("error") && json["error"].isString()) {
    response.error = json["error"].asString();
  }
  if (response.videoPath.empty() && response.error.empty()) {
    response.error = "video response missing video_path";
  }
  return response;
}

constexpr size_t DEFAULT_MAX_JOBS = 10000;
// Python job_retention_seconds
constexpr int64_t DEFAULT_JOB_RETENTION_SECONDS = 86400;
// Task ids of canary probes. Probes are told apart by FLAG_CANARY, not by the
// id; the high range only keeps them clear of request ids in the logs.
constexpr uint32_t CANARY_TASK_ID_BASE = 0xF0000000U;

int64_t envInt64(const char* name, int64_t fallback) {
  const char* value = std::getenv(name);
  if (value == nullptr || *value == '\0') return fallback;
  char* end = nullptr;
  const long long parsed = std::strtoll(value, &end, 10);
  return (end != value && *end == '\0') ? static_cast<int64_t>(parsed)
                                        : fallback;
}

// Same as VideoIpcRunner::processJsonTask: the finished mp4 is made faststart
// once, here, so /download can stream the file as it is.
void faststartFinishedMp4(const std::string& path, uint32_t taskId) {
  if (path.size() <= 4 || path.rfind("mock://", 0) == 0 ||
      path.compare(path.size() - 4, 4, ".mp4") != 0) {
    return;
  }
  switch (tt::utils::faststartInPlace(path)) {
    case tt::utils::FaststartResult::AlreadyFaststart:
      TT_LOG_INFO("[VideoService] task {} mp4 already faststart", taskId);
      break;
    case tt::utils::FaststartResult::Remuxed:
      TT_LOG_INFO("[VideoService] task {} faststart remux done", taskId);
      break;
    case tt::utils::FaststartResult::Failed:
      TT_LOG_WARN(
          "[VideoService] task {} faststart remux failed, keeping original",
          taskId);
      break;
  }
}

// The environment a worker process gets from WorkerManager
// (populateCommonWorkerEnv for video), set in this process before the runner
// starts when the runner lives on a thread of the server.
void setWorkerEnvInProcess(const config::VideoConfig& cfg) {
  ::setenv("TT_WORKER_ID", std::to_string(cfg.worker_id).c_str(), 1);
  ::setenv("TT_VISIBLE_DEVICES", cfg.visible_devices.c_str(), 1);
  ::setenv("OMP_NUM_THREADS", "2", 1);
  ::setenv("MKL_NUM_THREADS", "2", 1);
  ::setenv("TORCH_NUM_THREADS", "1", 1);
  if (const char* throttle = std::getenv("DEFAULT_THROTTLE_LEVEL");
      throttle && *throttle) {
    ::setenv("TT_MM_THROTTLE_PERF", throttle, 1);
  }
  if (const char* metalHome = std::getenv("TT_METAL_HOME");
      metalHome && *metalHome) {
    std::string deviceSuffix = cfg.visible_devices;
    std::replace(deviceSuffix.begin(), deviceSuffix.end(), ',', '_');
    ::setenv("TT_METAL_CACHE",
             (std::string(metalHome) + "/built/" + deviceSuffix).c_str(), 1);
  }
}

// tt-metal locks every chip with a robust mutex owned by the thread that opened
// the device, and releases it when its MetalContext is destroyed. Left to the
// atexit handler that runs on the main thread, that unlock fails (EPERM) and
// the process aborts at exit. So the runner thread, which opened the device,
// destroys the contexts itself (tt::tt_metal::detail::ReleaseOwnership,
// tt_metal.hpp) once the runner has closed its mesh. libtt_metal is loaded by
// the embedded Python (ttnn); nothing to do when it is not loaded (the mock
// runner).
void releaseDeviceContextOnThisThread() {
  void* lib = ::dlopen("libtt_metal.so", RTLD_LAZY | RTLD_NOLOAD);
  if (lib == nullptr) return;
  using ReleaseFn = void (*)();
  auto release = reinterpret_cast<ReleaseFn>(
      ::dlsym(lib, "_ZN2tt8tt_metal6detail16ReleaseOwnershipEv"));
  if (release == nullptr) {
    TT_LOG_WARN(
        "[VideoService] tt::tt_metal::detail::ReleaseOwnership not found; the "
        "device context is left to the exit handler");
  } else {
    release();
    TT_LOG_INFO("[VideoService] Device context released on the runner thread");
  }
  ::dlclose(lib);
}

// Outputs are published only where a client can read their URL: on a
// deployment without /v1/jobs an upload would never be seen.
std::unique_ptr<utils::OutputStore> outputStoreForDeployment() {
  const auto deployment = domain::video::servedVideoDeployment();
  if (domain::video::servesGenerationsApi(deployment) ||
      domain::video::servesLtx()) {
    return utils::OutputStore::fromEnv();
  }
  const char* store = std::getenv("OUTPUT_STORE");
  if (store != nullptr && std::string(store) == "s3") {
    TT_LOG_WARN(
        "[VideoService] OUTPUT_STORE=s3 is ignored: this deployment does not "
        "serve /v1/jobs, so no output is published");
  }
  return nullptr;
}

}  // namespace

// Output folder of the real device runner: where results may be deleted, and
// the startup purge. The purge removes only files named like this server's own
// results (<uuid>.mp4, <uuid>_silent.mp4), and only when no other server holds
// the folder: each server keeps a lock on `.tt_video_server.lock` in it for its
// whole life (released by the kernel when the process dies). So a second
// server sharing the folder, or a folder with the user's own clips, loses
// nothing. TT_VIDEO_PURGE_ON_START=0 turns the purge off.
void VideoService::prepareOutputDir() {
  const auto outDir = utils::resolveVideoOutputDir();
  outputDir_ = outDir;
  if (const std::string err = utils::checkDirWritable(outDir); !err.empty()) {
    // Not fatal: the problem may be fixed while the server runs, and every
    // request is checked again (503 until then).
    TT_LOG_ERROR(
        "[VideoService] Video output directory is not usable: {}. Requests "
        "get 503 until it is fixed.",
        err);
  }
  jobs.setOutputRoot(outDir);
  bool heldByOther = false;
  outputDirLockFd_ = utils::lockOutputDir(outDir, heldByOther);
  const char* purge = std::getenv("TT_VIDEO_PURGE_ON_START");
  if (purge != nullptr && std::string(purge) == "0") return;
  if (outputDirLockFd_ < 0) {
    TT_LOG_WARN("[VideoService] Startup purge of '{}' skipped: {}",
                outDir.string(),
                heldByOther ? "another video server uses this directory"
                            : "the directory lock could not be taken");
    return;
  }
  const size_t removed = utils::purgeOrphanMp4(outDir);
  TT_LOG_INFO("[VideoService] Startup purge of '{}': removed {} orphan mp4",
              outDir.string(), removed);
}

// Only the number of DEVICE_IDS groups decides: one group means one device
// (or one mesh), so one runner and no second process; several groups need one
// worker process each.
bool VideoService::useInProcess() { return config::numWorkers() == 1; }

VideoService::VideoService(
    config::VideoConfig config,
    std::unique_ptr<tt::worker::WorkerManager> workerManager,
    std::unique_ptr<tt::ipc::media_payload::MediaPayloadQueueSet> queueManager)
    : BaseAsyncService("VideoService", std::move(workerManager),
                       std::move(queueManager)),
      videoConfig(std::move(config)),
      payloadDir(std::filesystem::temp_directory_path() /
                 ("tt-video-ipc-" + std::to_string(::getpid()))),
      jobs(
          static_cast<size_t>(std::max<int64_t>(
              1, envInt64("MAX_JOBS", static_cast<int64_t>(DEFAULT_MAX_JOBS)))),
          envInt64("JOB_RETENTION_SECONDS", DEFAULT_JOB_RETENTION_SECONDS)),
      outputStore_(outputStoreForDeployment()) {
  std::filesystem::create_directories(payloadDir);
  if (videoConfig.runner_type == config::ModelRunnerType::VIDEO_DEVICE) {
    prepareOutputDir();
  }
  makeCanaryMonitor();
  TT_LOG_INFO(
      "[VideoService] Initialized worker-backed video service "
      "(workers={}, max_queue_size={}, payload_dir='{}')",
      numWorkers(), this->maxQueueSize, payloadDir.string());
  // Last: a joinable thread must not exist while anything above can still
  // throw (the destructor would not run and std::terminate would).
  startThreads();
}

// In-process mode. The same limits, sweeper and output directory handling as
// the worker-backed constructor, but no payload directory (requests travel as
// objects, not files) and no WorkerManager.
VideoService::VideoService(config::VideoConfig config)
    : BaseAsyncService("VideoService", nullptr, nullptr),
      videoConfig(std::move(config)),
      jobs(
          static_cast<size_t>(std::max<int64_t>(
              1, envInt64("MAX_JOBS", static_cast<int64_t>(DEFAULT_MAX_JOBS)))),
          envInt64("JOB_RETENTION_SECONDS", DEFAULT_JOB_RETENTION_SECONDS)),
      outputStore_(outputStoreForDeployment()),
      inProcess_(true) {
  videoConfig.worker_id = 0;
  videoConfig.visible_devices = config::visibleDevicesForWorker(0);
  if (videoConfig.runner_type == config::ModelRunnerType::VIDEO_DEVICE) {
    prepareOutputDir();
  }
  makeCanaryMonitor();
  TT_LOG_INFO(
      "[VideoService] Initialized in-process video service (runner on a "
      "thread of this process, in-memory queue, max_queue_size={}, "
      "devices='{}')",
      this->maxQueueSize, videoConfig.visible_devices);
  startThreads();  // last, see the other constructor
}

VideoService::~VideoService() {
  stopSweeper();
  stop();
  // After stop(): a task that ends while the service stops still enqueues.
  stopUploader();
  if (outputDirLockFd_ >= 0) ::close(outputDirLockFd_);
}

// Both modes: isModelReady() and currentQueueSize() are overridden per mode,
// and sendCanaryProbe() picks the shm queue or the in-process runner thread.
void VideoService::makeCanaryMonitor() {
  canary = std::make_unique<CanaryMonitor>(
      CanaryConfig::fromEnv(), runnerInUse(),
      CanaryMonitor::Hooks{[this] { return isModelReady(); },
                           [this](bool deep, double timeoutSeconds) {
                             return sendCanaryProbe(deep, timeoutSeconds);
                           },
                           [this] { return runningTaskCount(); }});
}

std::optional<CanaryStatus> VideoService::canaryStatus() const {
  if (!canary) return std::nullopt;
  return canary->status();
}

CanaryProbeResult VideoService::sendCanaryProbe(bool deep,
                                                double timeoutSeconds) {
  using Clock = std::chrono::steady_clock;
  std::unique_lock<std::mutex> lock(canaryMutex);
  if (canaryStopping) return {CanaryProbeOutcome::Skipped, 0.0};

  if (canaryProbe.taskId == 0) {
    canarySeq = (canarySeq + 1) & 0x0FFFFFFFU;
    const uint32_t taskId = CANARY_TASK_ID_BASE | canarySeq;
    canaryProbe = OutstandingProbe{};
    canaryProbe.taskId = taskId;
    canaryProbe.deep = deep;
    canaryProbe.timeoutSeconds = timeoutSeconds;
    canaryProbe.sentAt = Clock::now();
    bool pushed = false;
    if (inProcess_) {
      // The runner thread takes the probe before its next task and answers
      // through deliverCanaryAnswer(). Lock order: canaryMutex, then inMutex_.
      std::lock_guard<std::mutex> inLock(inMutex_);
      if (!inStop_ && !inLoopExited_.load(std::memory_order_acquire)) {
        inProcessProbe = InProcessProbe{taskId, deep};
        pushed = true;
      }
    } else {
      try {
        // Never blocks: the queue has one slot reserved for the probe, and a
        // full queue means the system is busy, not dead (Python skips too).
        pushed =
            queueSet() != nullptr && queueSet()->taskQueue &&
            queueSet()->taskQueue->tryPush(
                tt::ipc::media_payload::MediaPayloadTask::canary(taskId, deep));
      } catch (const std::exception& e) {
        TT_LOG_WARN("[VideoService] Canary probe push failed: {}", e.what());
      }
    }
    if (!pushed) {
      TT_LOG_WARN("[VideoService] Cannot queue the canary probe; skipping it");
      canaryProbe = OutstandingProbe{};
      return {CanaryProbeOutcome::Skipped, 0.0};
    }
    if (inProcess_) inCv_.notify_one();
  } else if (deep && !canaryProbe.deep) {
    // An earlier shallow probe was never answered. A deep probe must not wait
    // on it (for the long deep timeout) and count its miss as a deep one: skip
    // it, and the next shallow probe waits for the stuck one again.
    return {CanaryProbeOutcome::Skipped, 0.0};
  }
  // Otherwise an earlier probe was never answered. Wait for that one again; a
  // second probe on the queue would only pile up behind a stuck worker.

  canaryProbe.waiting = true;
  const bool answered = canaryCv.wait_for(
      lock, std::chrono::duration<double>(timeoutSeconds),
      [this] { return canaryProbe.answered || canaryStopping; });
  canaryProbe.waiting = false;
  if (canaryStopping && !canaryProbe.answered) {
    return {CanaryProbeOutcome::Skipped, 0.0};
  }
  if (!answered) {
    TT_LOG_WARN(
        "[VideoService] Canary {} probe (task {}) timed out after {:.1f}s",
        deep ? "deep" : "shallow", canaryProbe.taskId, timeoutSeconds);
    return {CanaryProbeOutcome::Miss, 0.0};
  }
  const OutstandingProbe done = canaryProbe;
  canaryProbe = OutstandingProbe{};
  const double latencySeconds =
      std::chrono::duration<double>(done.answeredAt - done.sentAt).count();
  if (latencySeconds > done.timeoutSeconds) {
    // The answer to a probe that already timed out on an earlier tick, found
    // while this tick waited for it again. Drop it like deliverCanaryAnswer()
    // drops one that arrives between ticks: the miss is counted, and the next
    // probe proves the recovery.
    TT_LOG_INFO(
        "[VideoService] Late canary result for task {} ({:.1f}s, limit "
        "{:.1f}s)",
        done.taskId, latencySeconds, done.timeoutSeconds);
    return {CanaryProbeOutcome::Skipped, 0.0};
  }
  if (deep && !done.deep) {
    // A late answer to a shallow probe says nothing about the device; count
    // neither way and let the next deep probe ask again.
    return {CanaryProbeOutcome::Skipped, 0.0};
  }
  if (!done.error.empty()) {
    TT_LOG_WARN("[VideoService] Canary probe returned error: {}", done.error);
    return {CanaryProbeOutcome::Miss, 0.0};
  }
  return {CanaryProbeOutcome::Success, latencySeconds};
}

bool VideoService::interceptResult(size_t workerIdx, const IpcResult& result) {
  if (!result.isCanary()) return false;
  deliverCanaryAnswer(result.task_id, result.error,
                      "worker " + std::to_string(workerIdx));
  return true;
}

void VideoService::deliverCanaryAnswer(uint32_t taskId,
                                       const std::string& error,
                                       const std::string& from) {
  std::lock_guard<std::mutex> lock(canaryMutex);
  if (taskId != canaryProbe.taskId) {
    TT_LOG_WARN("[VideoService] Stale canary reply for task {} from {}", taskId,
                from);
    return;
  }
  if (!canaryProbe.waiting) {
    // Answered after its wait ran out and before the next tick: the miss is
    // already counted, so drop it (Python logs a late canary result too).
    TT_LOG_INFO(
        "[VideoService] Late canary result for task {} after its timeout",
        taskId);
    canaryProbe = OutstandingProbe{};
    return;
  }
  canaryProbe.answered = true;
  canaryProbe.error = error;
  canaryProbe.answeredAt = std::chrono::steady_clock::now();
  canaryCv.notify_all();
}

void VideoService::answerCanaryInProcess(const InProcessProbe& probe) {
  std::string error;
  try {
    if (!inRunner_->healthCheck(probe.deep)) {
      error = "health check returned false";
    }
  } catch (const std::exception& e) {
    error = std::string("health check raised: ") + e.what();
  } catch (...) {
    error = "health check raised an unknown error";
  }
  if (!error.empty()) {
    TT_LOG_WARN("[VideoService] In-process canary {} probe failed: {}",
                probe.deep ? "deep" : "shallow", error);
  }
  deliverCanaryAnswer(probe.taskId, error, "the in-process runner");
}

void VideoService::startSweeper() {
  sweepIntervalSeconds_ = envInt64("JOB_CLEANUP_INTERVAL_SECONDS", 300);
  maxStuckSeconds_ = envInt64("JOB_MAX_STUCK_TIME_SECONDS", 10800);
  if (sweepIntervalSeconds_ <= 0) return;
  sweeper_ = std::thread([this] {
    std::unique_lock<std::mutex> lock(sweeperMutex_);
    while (!sweeperCv_.wait_for(lock,
                                std::chrono::seconds(sweepIntervalSeconds_),
                                [this] { return sweeperStop_; })) {
      lock.unlock();
      const auto result = jobs.sweep(maxStuckSeconds_);
      tt::metrics::ServerMetrics::instance().onVideoSweep(result.evicted,
                                                          result.stuck);
      refreshJobGauges();
      if (result.evicted != 0 || result.stuck != 0) {
        TT_LOG_INFO("[VideoService] Job cleanup: evicted={} stuck_failed={}",
                    result.evicted, result.stuck);
      }
      lock.lock();
    }
  });
}

void VideoService::stopSweeper() {
  {
    std::lock_guard<std::mutex> lock(sweeperMutex_);
    sweeperStop_ = true;
  }
  sweeperCv_.notify_all();
  if (sweeper_.joinable()) sweeper_.join();
}

std::string VideoService::runnerInUse() const {
  if (!videoConfig.pythonRunner.empty()) return videoConfig.pythonRunner;
  return config::toClientRunnerName(videoConfig.runner_type);
}

// Python Job.model: SERVED_MODEL_NAME, else the model weights path.
std::string VideoService::servedModelName() const {
  if (const char* name = std::getenv("SERVED_MODEL_NAME");
      name != nullptr && *name != '\0') {
    return name;
  }
  if (!videoConfig.model_weights_path.empty()) {
    return videoConfig.model_weights_path;
  }
  return runnerInUse();
}

Json::Value VideoService::createJob(domain::VideoGenerateRequest request) {
  if (!isModelReady()) {
    throw std::runtime_error("Video service not ready");
  }
  const uint32_t taskId = request.task_id;
  // Python order (_enforceAdmissionLimits): outstanding jobs vs queue size
  // (429) first, then stored records vs max jobs (503). Both are checked in
  // create(), under the store lock, so two requests cannot both pass the check.
  Json::Value metadata;
  try {
    metadata = jobs.create(taskId, servedModelName(),
                           request.toJson(/*withMedia=*/false), maxQueueSize);
  } catch (const ActiveJobLimitException&) {
    throw QueueFullException{};
  }
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    jobTasks_.insert(taskId);
  }
  try {
    submitRequestAsync(std::move(request),
                       [this, taskId](domain::video::VideoResponse&& r) {
                         // This runs on the thread that feeds the device, so an
                         // upload is handed to the uploader and the next task
                         // starts at once.
                         if (r.error.empty() && enqueueUpload(taskId, r))
                           return;
                         finishJob(taskId, r, /*publish=*/false);
                       });
  } catch (...) {
    {
      std::lock_guard<std::mutex> lock(submitMutex_);
      jobTasks_.erase(taskId);
    }
    jobs.erase(taskId);
    throw;
  }
  refreshJobGauges();
  return metadata;
}

std::string VideoService::outputDirError() const {
  if (outputDir_.empty()) return {};
  return utils::checkDirWritable(outputDir_);
}

void VideoService::discardSyncResult(const std::string& path) const {
  if (path.empty() || path.rfind("mock://", 0) == 0) return;
  if (!outputDir_.empty() && !utils::isInsideDir(path, outputDir_)) {
    TT_LOG_WARN("[VideoService] Refusing to delete '{}': outside '{}'", path,
                outputDir_.string());
    return;
  }
  std::error_code ec;
  std::filesystem::remove(path, ec);
}

std::optional<uint32_t> VideoService::resolveJobId(
    const std::string& publicId) const {
  return jobs.resolve(publicId);
}

std::optional<Json::Value> VideoService::getJob(uint32_t jobId) {
  if (outputStore_ && jobs.markJobsWithLostOutput(jobId)) refreshJobGauges();
  return jobs.get(jobId);
}

Json::Value VideoService::listJobs() {
  if (outputStore_ && jobs.markJobsWithLostOutput()) refreshJobGauges();
  return jobs.list();
}

std::optional<std::string> VideoService::jobResultPath(uint32_t jobId) const {
  return jobs.resultPath(jobId);
}

std::optional<std::string> VideoService::jobOutputUrl(uint32_t jobId) const {
  if (!outputStore_) return std::nullopt;
  const auto key = jobs.outputKey(jobId);
  if (!key) return std::nullopt;
  return outputStore_->presignedUrl(*key);
}

void VideoService::finishJob(uint32_t taskId,
                             const domain::video::VideoResponse& r,
                             bool publish) {
  // Published before the job completes. A failed upload leaves no key, so
  // the job completes and its URL is the content route.
  std::string outputKey;
  if (publish) {
    try {
      outputKey = publishJobOutput(taskId, r.videoPath);
    } catch (const std::exception& e) {
      TT_LOG_WARN(
          "[VideoService] Task {}: output upload failed, serving the local "
          "copy: {}",
          taskId, e.what());
    }
  }
  // Counted by what the job ended as: a cancelled or stale job's discarded
  // result is not an "ok" task.
  if (const auto ok = jobs.complete(taskId, r.videoPath, r.error, outputKey)) {
    auto& metrics = tt::metrics::ServerMetrics::instance();
    metrics.onVideoTaskDone(*ok, r.generationTimeSeconds, r.e2eSeconds);
    if (*ok) recordVideoStages(r);
  }
  refreshJobGauges();
}

bool VideoService::enqueueUpload(uint32_t taskId,
                                 const domain::video::VideoResponse& r) {
  {
    std::lock_guard<std::mutex> lock(uploadMutex_);
    if (!uploader_.joinable() || uploadStop_) return false;
    uploadQueue_.emplace_back(taskId, r);
  }
  uploadCv_.notify_one();
  return true;
}

void VideoService::startThreads() {
  startSweeper();
  try {
    startUploader();
  } catch (...) {
    // The constructor is about to fail, so the destructor will not join the
    // sweeper for us.
    stopSweeper();
    throw;
  }
}

void VideoService::startUploader() {
  if (!outputStore_) return;
  uploader_ = std::thread([this] {
    std::unique_lock<std::mutex> lock(uploadMutex_);
    for (;;) {
      uploadCv_.wait(lock,
                     [this] { return uploadStop_ || !uploadQueue_.empty(); });
      if (uploadQueue_.empty()) return;
      const auto [taskId, response] = std::move(uploadQueue_.front());
      uploadQueue_.pop_front();
      // Jobs still waiting at shutdown complete with their local copy, so
      // the process does not wait for one upload per job.
      const bool publish = !uploadStop_;
      lock.unlock();
      finishJob(taskId, response, publish);
      lock.lock();
    }
  });
}

void VideoService::stopUploader() {
  {
    std::lock_guard<std::mutex> lock(uploadMutex_);
    uploadStop_ = true;
  }
  uploadCv_.notify_all();
  if (uploader_.joinable()) uploader_.join();
}

std::string VideoService::publishJobOutput(uint32_t taskId,
                                           const std::string& videoPath) {
  // `mock://` results are not files, and a path outside the output dir is
  // failed by jobs.complete().
  if (!outputStore_ || videoPath.empty() ||
      videoPath.rfind("mock://", 0) == 0 ||
      !jobs.isResultPathAllowed(videoPath)) {
    return {};
  }
  // complete() drops the result of a job that was deleted, cancelled or
  // failed while it ran.
  const auto job = jobs.get(taskId);
  if (!job) return {};
  const std::string status = (*job)["status"].asString();
  if (status != "queued" && status != "in_progress") return {};
  return outputStore_->upload(videoPath, (*job)["id"].asString(), "video/mp4");
}

std::optional<Json::Value> VideoService::cancelJob(uint32_t jobId) {
  if (inProcess_) {
    // The queue is in this process: a job that is still queued is taken out of
    // it, so no cancel marker is needed. The lock makes "queued in the job
    // table" and "still in the deque" one decision (the runner thread marks a
    // job in progress under the same lock when it takes it).
    std::optional<Json::Value> cancelled;
    bool removedFromQueue = false;
    {
      std::lock_guard<std::mutex> lock(inMutex_);
      cancelled = jobs.cancel(jobId);
      if (cancelled) {
        auto it = std::find_if(inQueue_.begin(), inQueue_.end(),
                               [jobId](const InProcessTask& task) {
                                 return task.request.task_id == jobId;
                               });
        if (it != inQueue_.end()) {
          inQueue_.erase(it);
          removedFromQueue = true;
        }
      }
    }
    if (removedFromQueue) {
      std::lock_guard<std::mutex> lock(submitMutex_);
      jobTasks_.erase(jobId);  // its task never runs
    }
    if (cancelled) {
      TT_LOG_INFO(
          "[VideoService] Cancel requested for task {}: job is now {}{}", jobId,
          (*cancelled)["status"].asString(),
          removedFromQueue
              ? " (queued, removed from the queue)"
              : ((*cancelled)["status"].asString() == "cancelling"
                     ? " (already running, result will be discarded)"
                     : " (queued, not in the queue yet; the runner will skip "
                       "it)"));
    }
    refreshJobGauges();
    return cancelled;
  }
  auto cancelled = jobs.cancel(jobId);
  if (cancelled) {
    // "cancelled": the job was still queued, the worker will skip its task.
    // "cancelling": the worker already runs it; the run is not interrupted and
    // its result is dropped when it returns.
    const std::string newStatus = (*cancelled)["status"].asString();
    // Only a queued task needs the marker (the worker checks it before it
    // starts). A running one never looks again, and its worker may finish and
    // remove the task's files before a marker written now, which would then
    // stay in the payload folder until shutdown.
    if (newStatus == "cancelled") {
      std::ofstream marker(tt::ipc::media_payload::cancelMarkerPath(
          payloadPath(jobId, "request"), jobId));
      if (!marker) {
        TT_LOG_WARN("[VideoService] Could not write cancel marker for task {}",
                    jobId);
      }
    }
    TT_LOG_INFO("[VideoService] Cancel requested for task {}: job is now {}{}",
                jobId, newStatus,
                newStatus == "cancelling"
                    ? " (already running, result will be discarded)"
                    : " (queued, worker will skip it)");
  }
  refreshJobGauges();
  return cancelled;
}

// The cancel marker is deliberately left in place: a job cancelled while queued
// is terminal (so it can be deleted) but its task still sits in the shm queue,
// and the worker must still see the marker to skip it. cleanupTask() removes it
// when the worker's result for that task arrives.
bool VideoService::deleteJob(uint32_t jobId) {
  const bool removed = jobs.remove(jobId);
  refreshJobGauges();
  return removed;
}

void VideoService::removeCancelMarker(uint32_t taskId) const {
  std::error_code ec;
  std::filesystem::remove(tt::ipc::media_payload::cancelMarkerPath(
                              payloadPath(taskId, "request"), taskId),
                          ec);
}

void VideoService::onTaskClaimed(
    size_t /*workerIdx*/, const IpcResult& result,
    std::chrono::steady_clock::time_point /*claimTime*/, double queueWaitMs,
    double shmEnqueueMs) {
  auto& metrics = tt::metrics::ServerMetrics::instance();
  metrics.onVideoTaskClaimed(queueWaitMs / 1000.0);
  metrics.onVideoOverhead(
      tt::metrics::ServerMetrics::VideoOverheadPhase::ShmEnqueue,
      shmEnqueueMs / 1000.0);
  jobs.markInProgress(result.getTaskId());
  refreshJobGauges();
}

void VideoService::onTaskCompleted(
    size_t /*workerIdx*/, const IpcResult& /*result*/,
    std::chrono::steady_clock::time_point gotResultTime,
    std::chrono::steady_clock::time_point doneTime) {
  tt::metrics::ServerMetrics::instance().onVideoOverhead(
      tt::metrics::ServerMetrics::VideoOverheadPhase::ResponseHandling,
      std::chrono::duration<double>(doneTime - gotResultTime).count());
  refreshJobGauges();
}

void VideoService::refreshJobGauges() const {
  tt::metrics::ServerMetrics::instance().setVideoJobs(jobs.countByStatus());
}

std::string VideoService::validateRequest(
    const domain::VideoGenerateRequest& /*request*/) const {
  if (!isModelReady()) {
    return "Video service not ready";
  }
  return {};
}

VideoService::IpcTask VideoService::buildIpcTask(
    const domain::VideoGenerateRequest& request) {
  const auto submitTime = std::chrono::steady_clock::now();
  const auto reqPath = payloadPath(request.task_id, "request");
  const auto respPath = payloadPath(request.task_id, "response");
  writeJsonFile(reqPath, request.toJson());
  tt::metrics::ServerMetrics::instance().onVideoOverhead(
      tt::metrics::ServerMetrics::VideoOverheadPhase::RequestWrite,
      std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                    submitTime)
          .count());
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    submitTimes_[request.task_id] = submitTime;
  }

  IpcTask task;
  task.task_id = request.task_id;
  task.request_path = reqPath;
  task.response_path = respPath;
  return task;
}

domain::video::VideoResponse VideoService::buildResponse(
    uint32_t taskId, const IpcResult& result) {
  domain::video::VideoResponse response(taskId);
  response.generationTimeSeconds = result.generation_time_seconds;
  if (!result.error.empty()) {
    response.error = result.error;
  } else {
    try {
      auto body = readJsonFile(payloadPath(taskId, "response"));
      response = responseFromJson(taskId, body);
      response.generationTimeSeconds = result.generation_time_seconds;
    } catch (const std::exception& e) {
      response.error = e.what();
    }
  }
  // Telemetry: submit -> result popped (called before cleanupTask).
  double e2eSeconds = 0.0;
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    auto it = submitTimes_.find(taskId);
    if (it != submitTimes_.end()) {
      e2eSeconds = std::chrono::duration<double>(
                       std::chrono::steady_clock::now() - it->second)
                       .count();
    }
  }
  response.e2eSeconds = e2eSeconds;
  // A job's outcome is only known once jobs.complete() has applied the final
  // status (a cancelled or stale job's result is discarded), so a job records
  // its outcome in createJob(). A request without a job (sync mode) is done
  // now.
  bool belongsToJob = false;
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    belongsToJob = jobTasks_.count(taskId) > 0;
  }
  if (!belongsToJob) {
    auto& metrics = tt::metrics::ServerMetrics::instance();
    metrics.onVideoTaskDone(response.error.empty(),
                            result.generation_time_seconds, e2eSeconds);
    recordVideoStages(response);
  }
  return response;
}

void VideoService::cleanupTask(uint32_t taskId) {
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    submitTimes_.erase(taskId);
    jobTasks_.erase(taskId);
  }
  std::error_code ec;
  std::filesystem::remove(payloadPath(taskId, "request"), ec);
  std::filesystem::remove(payloadPath(taskId, "response"), ec);
  removeCancelMarker(taskId);
}

void VideoService::onStopped() {
  std::error_code ec;
  std::filesystem::remove_all(payloadDir, ec);
}

std::string VideoService::payloadPath(uint32_t taskId,
                                      const char* prefix) const {
  return (payloadDir /
          (std::string(prefix) + "-" + std::to_string(taskId) + ".json"))
      .string();
}

// ---------------------------------------------------------------------------
// In-process mode
// ---------------------------------------------------------------------------

void VideoService::start() {
  {
    std::lock_guard<std::mutex> lock(canaryMutex);
    canaryStopping = false;
    // A probe left over from before stop() would make the first probe of this
    // run wait for an answer that never comes. Lock order: canaryMutex, then
    // inMutex_.
    canaryProbe = OutstandingProbe{};
    std::lock_guard<std::mutex> inLock(inMutex_);
    inProcessProbe.reset();
  }
  startInMode();
  // The monitor only probes once isModelReady() is true (after the warmup).
  if (canary) canary->start();
}

void VideoService::startInMode() {
  if (!inProcess_) {
    BaseAsyncService::start();
    return;
  }
  {
    std::lock_guard<std::mutex> lock(inMutex_);
    if (inStarted_) return;
    inStarted_ = true;
    inStop_ = false;
  }
  // The runner thread and the HTTP threads read the environment while they
  // run; setenv() is only safe before they exist, so it all happens here, on
  // the thread that starts the service. The sweeper thread already runs (the
  // constructor starts it), but it only touches the job store and the metrics,
  // and the two JOB_* variables it needs were read before it was created.
  setWorkerEnvInProcess(videoConfig);
  if (videoConfig.runner_type == config::ModelRunnerType::VIDEO_DEVICE) {
    tt::runners::VideoDeviceRunner::prepareProcessEnvironment(videoConfig);
  }
  inThread_ = std::thread([this] { inProcessLoop(); });
}

void VideoService::stop() {
  // Wake a probe that is waiting for its answer, then stop the monitor before
  // the runner, the workers and the queues go away.
  {
    std::lock_guard<std::mutex> lock(canaryMutex);
    canaryStopping = true;
  }
  canaryCv.notify_all();
  if (canary) canary->stop();
  stopInMode();
}

void VideoService::stopInMode() {
  if (!inProcess_) {
    BaseAsyncService::stop();
    return;
  }
  {
    std::lock_guard<std::mutex> lock(inMutex_);
    if (!inStarted_) return;
    inStop_ = true;
  }
  inCv_.notify_all();
  if (inThread_.joinable()) {
    TT_LOG_INFO("[VideoService] Stopping the in-process runner...");
    // A running generation cannot be interrupted. Give it the same grace a
    // worker process gets; after that exit, so the device is not held by a
    // process that is shutting down.
    namespace defs = tt::config::defaults;
    for (unsigned waited = 0; waited < defs::WORKER_SHUTDOWN_GRACE_MS &&
                              !inLoopExited_.load(std::memory_order_acquire);
         waited += defs::SHUTDOWN_POLL_MS) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(defs::SHUTDOWN_POLL_MS));
    }
    if (!inLoopExited_.load(std::memory_order_acquire)) {
      TT_LOG_CRITICAL(
          "[VideoService] The runner did not finish within {} ms of stop(); "
          "exiting",
          defs::WORKER_SHUTDOWN_GRACE_MS);
      // _Exit skips destructors, so main()'s WorkerMetricsShm would not
      // unlink its segment; do it here (ENOENT is fine).
      shm_unlink(tt::config::workerMetricsShmName().c_str());
      std::_Exit(1);
    }
    inThread_.join();
  }
  failQueuedInProcess("Server shutting down");
  inRunner_.reset();  // already stopped by the runner thread
  inReady_.store(false, std::memory_order_release);
  {
    std::lock_guard<std::mutex> lock(inMutex_);
    inStarted_ = false;
  }
  TT_LOG_INFO("[VideoService] Stopped");
}

bool VideoService::isModelReady() const {
  if (!inProcess_) return BaseAsyncService::isModelReady();
  return inReady_.load(std::memory_order_acquire) &&
         !inFailed_.load(std::memory_order_acquire);
}

bool VideoService::hasFatalError() const {
  if (!inProcess_) return BaseAsyncService::hasFatalError();
  return inFailed_.load(std::memory_order_acquire);
}

size_t VideoService::currentQueueSize() const {
  if (!inProcess_) return BaseAsyncService::currentQueueSize();
  std::lock_guard<std::mutex> lock(inMutex_);
  return inQueue_.size() + (inRunning_ ? 1 : 0);
}

size_t VideoService::runningTaskCount() const {
  if (!inProcess_) return BaseAsyncService::runningTaskCount();
  std::lock_guard<std::mutex> lock(inMutex_);
  return inRunning_ ? 1 : 0;
}

std::vector<tt::worker::WorkerInfo> VideoService::getWorkerInfo() const {
  if (!inProcess_) return BaseAsyncService::getWorkerInfo();
  tt::worker::WorkerInfo info;
  info.worker_id = "0";
  info.is_ready = isModelReady();
  info.is_alive = !inFailed_.load(std::memory_order_acquire);
  info.pid = ::getpid();
  return {info};
}

void VideoService::submitRequestAsync(domain::VideoGenerateRequest request,
                                      Callback onComplete,
                                      std::function<bool()> clientGone) {
  if (!inProcess_) {
    BaseAsyncService::submitRequestAsync(std::move(request),
                                         std::move(onComplete));
    return;
  }
  this->preProcess(request);  // queue full -> QueueFullException
  domain::video::VideoResponse refused(request.task_id);
  if (inFailed_.load(std::memory_order_acquire)) {
    std::lock_guard<std::mutex> lock(inFailureMutex_);
    refused.error =
        inFailureReason_.empty() ? "Video runner failed" : inFailureReason_;
    onComplete(std::move(refused));
    return;
  }
  if (!isModelReady()) {
    refused.error = "Video service not ready";
    onComplete(std::move(refused));
    return;
  }
  enqueueInProcess(std::move(request), std::move(onComplete),
                   std::move(clientGone));
}

void VideoService::enqueueInProcess(domain::VideoGenerateRequest request,
                                    Callback onComplete,
                                    std::function<bool()> clientGone) {
  bool isJob = false;
  {
    // createJob() registers the task before it submits it, and deleteJob()
    // does not unregister it, so a job stays a job even when its record is
    // already gone. Read before inMutex_ is taken (cancelJob() takes the two
    // in the other order).
    std::lock_guard<std::mutex> lock(submitMutex_);
    isJob = jobTasks_.count(request.task_id) > 0;
  }
  bool stopping = false;
  {
    std::lock_guard<std::mutex> lock(inMutex_);
    // Decided under the lock stop() takes: a task is either queued before the
    // stop (and failed by failQueuedInProcess) or refused here, never left in a
    // queue nobody reads.
    stopping = inStop_ || inLoopExited_.load(std::memory_order_acquire);
    if (!stopping) {
      // The capacity check and the push are one decision: preProcess() has
      // looked at the queue earlier, but several HTTP threads can pass it
      // before any of them pushes (a synchronous request has no job record
      // for the store's own limit to count).
      if (inQueue_.size() + (inRunning_ ? 1 : 0) >= maxQueueSize) {
        throw QueueFullException{};
      }
      inQueue_.push_back(InProcessTask{
          std::move(request), std::move(onComplete),
          std::chrono::steady_clock::now(), isJob, std::move(clientGone)});
    }
  }
  if (stopping) {
    domain::video::VideoResponse refused(request.task_id);
    refused.error = "Server shutting down";
    if (onComplete) onComplete(std::move(refused));
    return;
  }
  inCv_.notify_one();
}

void VideoService::failQueuedInProcess(const std::string& error) {
  std::deque<InProcessTask> pending;
  {
    std::lock_guard<std::mutex> lock(inMutex_);
    pending.swap(inQueue_);
  }
  for (auto& task : pending) {
    domain::video::VideoResponse response(task.request.task_id);
    response.error = error;
    if (task.onComplete) task.onComplete(std::move(response));
  }
  refreshJobGauges();
}

domain::video::VideoResponse VideoService::runInProcessTask(
    const InProcessTask& task) {
  const uint32_t taskId = task.request.task_id;
  domain::video::VideoResponse response(taskId);
  const auto started = std::chrono::steady_clock::now();
  try {
    response.videoPath = inRunner_->run(task.request);
    response.stages = inRunner_->lastStageTimings();
    // Only a job's mp4 is streamed from disk (with seeks); a sync reply is
    // read whole and deleted, so the remux would only delay the next video.
    if (task.isJob) faststartFinishedMp4(response.videoPath, taskId);
    if (response.videoPath.empty()) {
      response.error = "video response missing video_path";
    }
  } catch (const std::exception& e) {
    response.error = e.what();
    TT_LOG_ERROR("[VideoService] task {} failed: {}", taskId, e.what());
  } catch (...) {
    response.error = "unknown video runner error";
    TT_LOG_ERROR("[VideoService] task {} failed: unknown", taskId);
  }
  response.generationTimeSeconds =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - started)
          .count();
  return response;
}

// The runner thread: creates and warms up the runner (the same factory a
// worker process uses), then takes tasks from the deque one at a time.
void VideoService::inProcessLoop() {
  try {
    // The interpreter (device runner) lives in the server process: keep the
    // server's own SIGINT / SIGTERM handlers.
    tt::runners::setVideoPythonSignalHandlers(false);
    using MediaRunner = tt::runners::IVideoRunner;
    inRunner_ = tt::utils::RunnerRegistry::instance().createMedia<MediaRunner>(
        config::ModelService::VIDEO, videoConfig.runner_type,
        config::RunnerConfig{videoConfig});
    if (!inRunner_) {
      throw std::runtime_error("no media runner registered for runner_type=" +
                               config::toString(videoConfig.runner_type));
    }
    TT_LOG_INFO("[VideoService] In-process runner warming up ({})",
                inRunner_->runnerType());
    if (!inRunner_->warmup()) {
      throw std::runtime_error("runner warmup failed");
    }
  } catch (const std::exception& e) {
    const std::string reason =
        std::string("Video runner failed to start: ") + e.what();
    TT_LOG_ERROR("[VideoService] {}", reason);
    {
      std::lock_guard<std::mutex> lock(inFailureMutex_);
      inFailureReason_ = reason;
    }
    inFailed_.store(true, std::memory_order_release);
    failQueuedInProcess(reason);
    if (inRunner_) inRunner_->stop();
    releaseDeviceContextOnThisThread();
    inLoopExited_.store(true, std::memory_order_release);
    return;
  }
  inReady_.store(true, std::memory_order_release);
  TT_LOG_INFO("[VideoService] In-process runner ready");

  while (true) {
    std::optional<InProcessTask> taken;
    std::optional<InProcessProbe> probe;
    bool cancelledBeforeClaim = false;
    {
      std::unique_lock<std::mutex> lock(inMutex_);
      inCv_.wait(lock, [this] {
        return inStop_ || !inQueue_.empty() || inProcessProbe.has_value();
      });
      if (inStop_) break;
      // A canary probe goes first: it returns at once, and the monitor only
      // sends one while no request is in flight.
      if (inProcessProbe) {
        probe = inProcessProbe;
        inProcessProbe.reset();
      }
    }
    if (probe) {
      answerCanaryInProcess(*probe);
      continue;
    }
    {
      std::unique_lock<std::mutex> lock(inMutex_);
      if (inStop_) break;
      if (inQueue_.empty()) continue;
      taken.emplace(std::move(inQueue_.front()));
      inQueue_.pop_front();
      // Under the lock, so cancelJob() sees either "still in the deque" or
      // "in progress", never a task that is neither. A job cancelled between
      // jobs.create() and the enqueue is not in the deque for cancelJob() to
      // remove; the claim refuses it here instead.
      if (jobs.claimForRun(taken->request.task_id, taken->isJob)) {
        inRunning_ = taken->request.task_id;
      } else {
        cancelledBeforeClaim = true;
      }
    }
    InProcessTask& task = *taken;
    if (cancelledBeforeClaim) {
      TT_LOG_INFO(
          "[VideoService] Skipping task {}: its job was cancelled before it "
          "was queued",
          task.request.task_id);
      {
        std::lock_guard<std::mutex> lock(submitMutex_);
        jobTasks_.erase(task.request.task_id);
      }
      refreshJobGauges();
      continue;
    }
    // Asked outside inMutex_: the answer comes from the connection's own
    // thread.
    if (task.clientGone && task.clientGone()) {
      TT_LOG_INFO(
          "[VideoService] Skipping sync task {}: its client disconnected while "
          "it was queued",
          task.request.task_id);
      {
        std::lock_guard<std::mutex> lock(inMutex_);
        inRunning_.reset();
      }
      domain::video::VideoResponse skipped(task.request.task_id);
      skipped.error = SYNC_CLIENT_GONE_ERROR;
      try {
        if (task.onComplete) task.onComplete(std::move(skipped));
      } catch (const std::exception& e) {
        TT_LOG_ERROR("[VideoService] task {}: skip callback failed: {}",
                     task.request.task_id, e.what());
      }
      refreshJobGauges();
      continue;
    }
    // Nothing a task does may end the loop: an exception that left this thread
    // would reach std::terminate and take the whole server down. The runner's
    // own errors are already turned into a failed response; this covers the
    // callbacks and the metrics around it.
    try {
      serveInProcessTask(task);
    } catch (const std::exception& e) {
      TT_LOG_ERROR("[VideoService] task {}: unexpected error after the run: {}",
                   task.request.task_id, e.what());
    } catch (...) {
      TT_LOG_ERROR("[VideoService] task {}: unexpected error after the run",
                   task.request.task_id);
    }
    {
      std::lock_guard<std::mutex> lock(inMutex_);
      inRunning_.reset();
    }
    refreshJobGauges();
  }
  // Stop requested: close the device here, on the thread that opened it.
  try {
    inRunner_->stop();
  } catch (const std::exception& e) {
    TT_LOG_ERROR("[VideoService] Stopping the runner failed: {}", e.what());
  } catch (...) {
    TT_LOG_ERROR("[VideoService] Stopping the runner failed");
  }
  releaseDeviceContextOnThisThread();
  inLoopExited_.store(true, std::memory_order_release);
}

// One claimed task: run it, record the metrics, hand the response to its
// callback.
void VideoService::serveInProcessTask(InProcessTask& task) {
  auto& metrics = tt::metrics::ServerMetrics::instance();
  const auto claimed = std::chrono::steady_clock::now();
  metrics.onVideoTaskClaimed(
      std::chrono::duration<double>(claimed - task.submitTime).count());
  refreshJobGauges();

  domain::video::VideoResponse response = runInProcessTask(task);

  const auto done = std::chrono::steady_clock::now();
  response.e2eSeconds =
      std::chrono::duration<double>(done - task.submitTime).count();
  // As in the worker mode (buildResponse): a job's outcome is recorded by
  // createJob()'s callback once jobs.complete() has applied the final status
  // (a cancelled job's result is discarded, not counted); a request without a
  // job (sync mode) is counted here.
  const uint32_t taskId = task.request.task_id;
  bool belongsToJob = false;
  {
    std::lock_guard<std::mutex> lock(submitMutex_);
    belongsToJob = jobTasks_.erase(taskId) > 0;
  }
  if (!belongsToJob) {
    metrics.onVideoTaskDone(response.error.empty(),
                            response.generationTimeSeconds,
                            response.e2eSeconds);
    recordVideoStages(response);
  }
  // inRunning_ stays set until the callback has recorded the result (the loop
  // clears it), so the queue size does not drop while the job is in progress.
  if (task.onComplete) task.onComplete(std::move(response));
  metrics.onVideoOverhead(
      tt::metrics::ServerMetrics::VideoOverheadPhase::ResponseHandling,
      std::chrono::duration<double>(std::chrono::steady_clock::now() - done)
          .count());
}

}  // namespace tt::services
