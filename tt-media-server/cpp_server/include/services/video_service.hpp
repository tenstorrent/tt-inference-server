// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "config/runner_config.hpp"
#include "domain/video/video_response.hpp"
#include "domain/video_generate_request.hpp"
#include "ipc/media_payload_ipc.hpp"
#include "runtime/runners/video_runner.hpp"
#include "runtime/worker/worker_manager.hpp"
#include "services/canary_monitor.hpp"
#include "services/request_pipeline.hpp"
#include "services/video_job_store.hpp"
#include "utils/output_store.hpp"

namespace tt::services {

/** The error a sync request's callback gets when its client disconnected
 *  while the request was queued, so the runner skipped it. */
inline constexpr const char* SYNC_CLIENT_GONE_ERROR =
    "client disconnected before the video started";

/** Video service backed by WorkerManager + MediaPayloadQueueSet.
 *
 * Job based, like the Python server: `createJob` enqueues the request and
 * returns the job metadata (id, status=queued) immediately; the client polls
 * `getJob` until `completed` and then downloads the mp4 via `resultPath`.
 * The device runner opens the chip, runs the Python DiT model selected by
 * MODEL_RUNNER, and the JSON `video_path` is the mp4 written for that job.
 *
 * Two ways to run the device runner:
 *  - worker process(es) (several DEVICE_IDS groups, or a multihost launch):
 *    tasks travel through the shared-memory queue as described above;
 *  - in process (one DEVICE_IDS group): the runner lives on a thread of this
 *    server process and the queue is a plain deque in memory. No shared
 *    memory, no request/response files, no second process. A cancelled job that
 *    is still queued is removed from the deque. Chosen by `useInProcess()`. */
class VideoService
    : public BaseAsyncService<domain::VideoGenerateRequest,
                              domain::video::VideoResponse,
                              tt::ipc::media_payload::MediaPayloadQueueSet> {
 public:
  VideoService(config::VideoConfig config,
               std::unique_ptr<tt::worker::WorkerManager> workerManager,
               std::unique_ptr<tt::ipc::media_payload::MediaPayloadQueueSet>
                   queueManager);
  /** In-process mode: no WorkerManager, no shared-memory queues. The runner is
   *  created and warmed up on the service's own thread (start()). */
  explicit VideoService(config::VideoConfig config);
  ~VideoService() override;

  /** True when the runner runs on a thread of the server: exactly one
   *  DEVICE_IDS group. Several groups run one worker process each. Nothing else
   *  (no variable) changes the choice. */
  static bool useInProcess();

  void start() override;
  void stop() override;
  bool isModelReady() const override;
  bool hasFatalError() const override;

  /** Same as the base class, plus the in-process queue. Used by the sync
   *  (`?async=false`) endpoint. In-process, a request whose `clientGone`
   *  answers true when the runner reaches it is not run: its callback gets
   *  SYNC_CLIENT_GONE_ERROR. */
  void submitRequestAsync(domain::VideoGenerateRequest request,
                          Callback onComplete,
                          std::function<bool()> clientGone = {});

  std::string runnerInUse() const override;
  std::optional<CanaryStatus> canaryStatus() const override;
  std::string servedModelName() const;

  /** Enqueue and return the job metadata (status "queued"). Throws
   *  QueueFullException, MaxJobsReachedException, or std::runtime_error when
   *  the model is not ready. */
  Json::Value createJob(domain::VideoGenerateRequest request);

  /** Empty when new work can be accepted; otherwise why the mp4 output
   *  directory cannot be written (the controller answers 503). Only checked
   *  for the real device runner; the mock runner writes no files. */
  std::string outputDirError() const;

  /** Deletes the mp4 of a synchronous request after its bytes were read (it
   *  has no job record, so nothing else would). Same rule as the job store:
   *  inside the output directory when there is one, never a `mock://` path. */
  void discardSyncResult(const std::string& path) const;

  /** Public job id (UUID) -> internal task id; nullopt = unknown/malformed. */
  std::optional<uint32_t> resolveJobId(const std::string& publicId) const;
  std::optional<Json::Value> getJob(uint32_t jobId) const;
  Json::Value listJobs() const;
  std::optional<std::string> jobResultPath(uint32_t jobId) const;
  /** Presigned output store URL of a completed job that was published. */
  std::optional<std::string> jobOutputUrl(uint32_t jobId) const;
  /** Whether a result file the runner reported may be served: the same rule a
   *  job's result goes through (inside the output directory). Used by the sync
   *  path, which has no job. */
  bool isResultPathAllowed(const std::string& path) const {
    return jobs.isResultPathAllowed(path);
  }
  /** How long a final job and its mp4 are kept (JOB_RETENTION_SECONDS). */
  int64_t jobRetentionSeconds() const { return jobs.retentionSeconds(); }
  /** nullopt = unknown or already terminal. */
  std::optional<Json::Value> cancelJob(uint32_t jobId);
  /** false = unknown; throws JobStillActiveException if not terminal. */
  bool deleteJob(uint32_t jobId);

 protected:
  std::string validateRequest(
      const domain::VideoGenerateRequest& request) const override;
  IpcTask buildIpcTask(const domain::VideoGenerateRequest& request) override;
  domain::video::VideoResponse buildResponse(uint32_t taskId,
                                             const IpcResult& result) override;
  void cleanupTask(uint32_t taskId) override;
  void onTaskClaimed(size_t workerIdx, const IpcResult& result,
                     std::chrono::steady_clock::time_point claimTime,
                     double queueWaitMs, double shmEnqueueMs) override;
  void onTaskCompleted(size_t workerIdx, const IpcResult& result,
                       std::chrono::steady_clock::time_point gotResultTime,
                       std::chrono::steady_clock::time_point doneTime) override;
  void onStopped() override;
  size_t currentQueueSize() const override;
  size_t runningTaskCount() const override;
  std::vector<tt::worker::WorkerInfo> getWorkerInfo() const override;
  bool interceptResult(size_t workerIdx, const IpcResult& result) override;

 private:
  std::string payloadPath(uint32_t taskId, const char* prefix) const;
  void removeCancelMarker(uint32_t taskId) const;
  void prepareOutputDir();

  config::VideoConfig videoConfig;
  std::filesystem::path payloadDir;
  std::filesystem::path outputDir_;  // empty when the runner writes no mp4
  int outputDirLockFd_ = -1;         // flock on the output dir, see .cpp
  /** Starts the sweeper and the uploader, or neither. */
  void startThreads();
  void startSweeper();
  void stopSweeper();

  VideoJobStore jobs;
  // Set when OUTPUT_STORE is s3: a job's mp4 is published there before the
  // job completes.
  std::unique_ptr<utils::OutputStore> outputStore_;
  /** Publishes a finished job's mp4; returns its object key, or empty when
   *  there is nothing to publish. Throws utils::OutputUploadError. */
  std::string publishJobOutput(uint32_t taskId, const std::string& videoPath);
  /** Gives a job its final status, after publishing its output if asked. */
  void finishJob(uint32_t taskId, const domain::video::VideoResponse& r,
                 bool publish);
  /** false when there is no uploader, so the caller finishes the job. */
  bool enqueueUpload(uint32_t taskId, const domain::video::VideoResponse& r);
  void startUploader();
  void stopUploader();
  // One thread publishes outputs in order, off the thread that runs tasks.
  std::thread uploader_;
  std::mutex uploadMutex_;
  std::condition_variable uploadCv_;
  std::deque<std::pair<uint32_t, domain::video::VideoResponse>> uploadQueue_;
  bool uploadStop_ = false;

  // Telemetry: when each task was handed to the pipeline (for e2e time).
  void refreshJobGauges() const;
  std::mutex submitMutex_;
  std::unordered_map<uint32_t, std::chrono::steady_clock::time_point>
      submitTimes_;
  // Tasks that belong to a job (not sync requests): their outcome is recorded
  // once the job has its final status. Guarded by submitMutex_.
  std::unordered_set<uint32_t> jobTasks_;

  // Periodic job cleanup (Python job_cleanup_interval_seconds etc.).
  int64_t sweepIntervalSeconds_ = 300;
  int64_t maxStuckSeconds_ = 10800;
  std::thread sweeper_;
  std::mutex sweeperMutex_;
  std::condition_variable sweeperCv_;
  bool sweeperStop_ = false;

  // ---- in-process mode (inProcess_) ----------------------------------------
  struct InProcessTask {
    domain::VideoGenerateRequest request;
    Callback onComplete;
    std::chrono::steady_clock::time_point submitTime;
    bool isJob = false;  // created by createJob(); false for a sync request
    // A sync request: true once its client has disconnected. Empty for a job.
    std::function<bool()> clientGone;
  };
  void enqueueInProcess(domain::VideoGenerateRequest request,
                        Callback onComplete,
                        std::function<bool()> clientGone = {});
  void inProcessLoop();
  void serveInProcessTask(InProcessTask& task);
  void failQueuedInProcess(const std::string& error);
  domain::video::VideoResponse runInProcessTask(const InProcessTask& task);

  bool inProcess_ = false;
  std::unique_ptr<tt::runners::IVideoRunner> inRunner_;
  std::thread inThread_;
  mutable std::mutex inMutex_;  // guards inQueue_, inRunning_, inStop_
  std::condition_variable inCv_;
  std::deque<InProcessTask> inQueue_;
  std::optional<uint32_t> inRunning_;  // task the runner is working on
  bool inStop_ = false;
  bool inStarted_ = false;
  std::atomic<bool> inReady_{false};
  std::atomic<bool> inFailed_{false};
  std::atomic<bool> inLoopExited_{false};
  mutable std::mutex inFailureMutex_;
  std::string inFailureReason_;
  // Canary monitor (services/canary_monitor.hpp). Worker mode: a probe is a
  // task with FLAG_CANARY on the same shm queue as the requests; the worker
  // answers it with a result that has FLAG_CANARY, which interceptResult()
  // takes. In-process mode: see inProcessProbe.
  CanaryProbeResult sendCanaryProbe(bool deep, double timeoutSeconds);
  /** Hands a probe's answer to the waiting sendCanaryProbe() (worker reply or
   *  the in-process runner thread). */
  void deliverCanaryAnswer(uint32_t taskId, const std::string& error,
                           const std::string& from);
  // In-process mode: the probe waits here (not in inQueue_) for the runner
  // thread, which answers it with the runner's healthCheck(). Guarded by
  // inMutex_.
  struct InProcessProbe {
    uint32_t taskId = 0;
    bool deep = false;
  };
  std::optional<InProcessProbe> inProcessProbe;
  void answerCanaryInProcess(const InProcessProbe& probe);
  void makeCanaryMonitor();
  void startInMode();
  void stopInMode();
  std::unique_ptr<CanaryMonitor> canary;
  std::mutex canaryMutex;
  std::condition_variable canaryCv;
  uint32_t canarySeq = 0;
  bool canaryStopping = false;
  // The probe on the queue (taskId 0 = none). At most one at a time: a probe
  // that timed out stays here until the worker answers it, and the next tick
  // waits for that one again instead of putting another probe on the queue.
  struct OutstandingProbe {
    uint32_t taskId = 0;
    bool deep = false;
    double timeoutSeconds = 0.0;  // of the tick that sent it
    bool waiting = false;
    bool answered = false;
    std::string error;
    std::chrono::steady_clock::time_point sentAt;
    std::chrono::steady_clock::time_point answeredAt;
  } canaryProbe;
};

}  // namespace tt::services
