// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "domain/video/video_job.hpp"
#include "utils/uuid.hpp"
#include "utils/video_output_dir.hpp"

namespace tt::services {

class MaxJobsReachedException : public std::runtime_error {
 public:
  MaxJobsReachedException() : std::runtime_error("Maximum job limit reached") {}
};

/** Too many jobs that are not finished (the video queue limit, HTTP 429). */
class ActiveJobLimitException : public std::runtime_error {
 public:
  ActiveJobLimitException()
      : std::runtime_error("Request queue is full, please retry later") {}
};

class JobStillActiveException : public std::logic_error {
 public:
  JobStillActiveException()
      : std::logic_error(
            "Job is still active; cancel it first and delete once it reaches "
            "a terminal state") {}
};

/**
 * Thread-safe in-memory job table (the C++ counterpart of Python JobManager).
 * Written by the Drogon I/O threads (submit/cancel/delete/poll) and by the
 * service's result-consumer threads (claim/complete), so every access takes
 * the mutex. Job records are small; the mp4 itself lives on disk.
 */
class VideoJobStore {
 private:
  using JobStatus = domain::video::JobStatus;
  using DirectoryId = std::pair<dev_t, ino_t>;

  struct LocalFallback {
    uint32_t id;
    std::string uuid;
    std::string path;
  };

 public:
  VideoJobStore(size_t maxJobs, int64_t retentionSeconds)
      : maxJobs_(maxJobs), retentionSeconds_(retentionSeconds) {}

  int64_t retentionSeconds() const { return retentionSeconds_; }

  /**
   * Limits the result files to this directory (Python validates the result path
   * before deleting). A result outside it is refused by complete(), and a file
   * outside it is never deleted. Unset = no restriction (unit tests).
   */
  void setOutputRoot(std::filesystem::path root) {
    const auto identity = directoryId(root);
    std::lock_guard<std::mutex> lock(mutex_);
    outputRoot_ = std::move(root);
    outputRootId = identity;
  }

  /**
   * Registers a new QUEUED job. The limits are checked under the same lock that
   * inserts the job, so concurrent requests cannot all pass a check made before
   * any of them is stored. Same order as Python: more than `maxActive` jobs
   * that are not finished throws ActiveJobLimitException (0 = no limit), then a
   * full table throws MaxJobsReachedException.
   */
  Json::Value create(uint32_t taskId, std::string model,
                     Json::Value requestParameters, size_t maxActive = 0) {
    std::lock_guard<std::mutex> lock(mutex_);
    evictExpiredLocked();
    if (maxActive > 0 && activeCountLocked() >= maxActive) {
      throw ActiveJobLimitException{};
    }
    if (jobs_.size() >= maxJobs_) throw MaxJobsReachedException{};
    domain::video::VideoJob job;
    job.taskId = taskId;
    job.uuid = utils::generateUuidV4();
    job.model = std::move(model);
    job.requestParameters = std::move(requestParameters);
    job.createdAt = domain::video::nowSeconds();
    auto json = job.toPublicJson();
    byUuid_.emplace(job.uuid, taskId);
    jobs_.emplace(taskId, std::move(job));
    return json;
  }

  /** Public job id (UUID) -> internal task id. nullopt = unknown / malformed.
   */
  std::optional<uint32_t> resolve(const std::string& publicId) const {
    if (!utils::isUuid(publicId)) return std::nullopt;
    std::string key = publicId;
    for (char& c : key)
      c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = byUuid_.find(key);
    if (it == byUuid_.end()) return std::nullopt;
    return it->second;
  }

  /** Jobs that are not terminal (Python: outstanding jobs vs max_queue_size).
   */
  size_t activeCount() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return activeCountLocked();
  }

  /** Jobs per status, indexed like `JobStatus` (queued, in_progress,
   *  completed, failed, cancelled, cancelling). For the telemetry gauges. */
  std::array<size_t, 6> countByStatus() const {
    std::array<size_t, 6> counts{};
    std::lock_guard<std::mutex> lock(mutex_);
    for (const auto& kv : jobs_) {
      ++counts[static_cast<size_t>(kv.second.status)];
    }
    return counts;
  }

  /** Drops a job that never reached the worker (submit threw). */
  void erase(uint32_t taskId) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(taskId);
    if (it == jobs_.end()) return;
    byUuid_.erase(it->second.uuid);
    jobs_.erase(it);
  }

  /**
   * Worker picked the task up. A cancel that raced in stays CANCELLING.
   */
  void markInProgress(uint32_t taskId) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(taskId);
    if (it == jobs_.end()) return;
    if (it->second.status == JobStatus::QUEUED) {
      it->second.status = JobStatus::IN_PROGRESS;
      it->second.progressAt = domain::video::nowSeconds();
    }
  }

  /**
   * The in-process runner takes a task: false when its job was cancelled (or
   * failed by the sweep) before the task reached the queue, so the task must
   * not run. A job that is queued becomes in progress. A task that is not a
   * job (`isJob` false: a synchronous request) has no record and always runs;
   * a job whose record is gone (cancelled, then deleted before the claim)
   * must not.
   */
  bool claimForRun(uint32_t taskId, bool isJob) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(taskId);
    if (it == jobs_.end()) return !isJob;
    if (it->second.status != JobStatus::QUEUED) {
      return !domain::video::isTerminal(it->second.status);
    }
    it->second.status = JobStatus::IN_PROGRESS;
    it->second.progressAt = domain::video::nowSeconds();
    return true;
  }

  struct SweepResult {
    size_t evicted = 0;
    size_t stuck = 0;
  };

  /**
   * Periodic cleanup (Python `_cleanup_old_jobs`): drops terminal jobs older
   * than the retention, and marks in-progress / cancelling jobs that made no
   * progress for `maxStuckSeconds` as failed (`stale_job`). A stuck job's
   * worker cannot be interrupted from here; if its result arrives later it is
   * discarded by complete(). `maxStuckSeconds <= 0` disables stuck detection.
   */
  SweepResult sweep(int64_t maxStuckSeconds) {
    std::lock_guard<std::mutex> lock(mutex_);
    SweepResult result;
    const size_t before = jobs_.size();
    evictExpiredLocked();
    result.evicted = before - jobs_.size();
    if (maxStuckSeconds <= 0) return result;
    const int64_t cutoff = domain::video::nowSeconds() - maxStuckSeconds;
    for (auto& [id, job] : jobs_) {
      const bool running = job.status == JobStatus::IN_PROGRESS ||
                           job.status == JobStatus::CANCELLING;
      if (running && job.progressAt != 0 && job.progressAt < cutoff) {
        job.status = JobStatus::FAILED;
        job.errorCode = "stale_job";
        job.errorMessage =
            "Job made no progress and was force-cancelled by cleanup";
        job.completedAt = domain::video::nowSeconds();
        ++result.stuck;
      }
    }
    return result;
  }

  /**
   * Final result from the worker. If the job was cancelled meanwhile the
   * result is discarded (and the produced file removed). A result path outside
   * the output root (see setOutputRoot) fails the job.
   *
   * Returns what the job ended as, for the task metrics: true = COMPLETED,
   * false = FAILED, nullopt = the result was discarded (cancelled, already
   * failed by sweep(), or the job is gone), which is neither a success nor a
   * failure of the task.
   *
   * `outputKey` is where the result was published in the output store (empty
   * when it was not).
   */
  std::optional<bool> complete(uint32_t taskId, const std::string& videoPath,
                               const std::string& error,
                               const std::string& outputKey = {}) {
    std::string orphanFile;
    std::optional<bool> outcome;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      auto it = jobs_.find(taskId);
      if (it == jobs_.end()) {
        orphanFile = videoPath;  // job was deleted while running
      } else {
        auto& job = it->second;
        if (job.status == JobStatus::FAILED && job.errorCode == "output_lost") {
          lock.unlock();
          std::fprintf(
              stderr,
              "[VideoJobStore] Task %u: ignoring late completion after "
              "output_lost\n",
              taskId);
          return std::nullopt;
        }
        if (job.status == JobStatus::FAILED && job.errorCode == "stale_job") {
          orphanFile = videoPath;  // already failed by sweep(); drop the result
          job.completedAt =
              job.completedAt ? job.completedAt : domain::video::nowSeconds();
        } else if (job.status == JobStatus::CANCELLING ||
                   job.status == JobStatus::CANCELLED) {
          job.completedAt = domain::video::nowSeconds();
          job.status = JobStatus::CANCELLED;
          orphanFile = videoPath;
        } else if (!error.empty()) {
          job.completedAt = domain::video::nowSeconds();
          job.status = JobStatus::FAILED;
          job.errorCode = "processing_error";
          job.errorMessage = error;
          outcome = false;
        } else if (!resultPathAllowed(videoPath)) {
          // The runner reported a file outside the result root. Storing it
          // would let /download serve it, so the job fails instead. The file is
          // not touched: it is not ours to delete.
          std::fprintf(stderr,
                       "[VideoJobStore] Task %u: result '%s' is outside the "
                       "output dir\n",
                       taskId, videoPath.c_str());
          job.completedAt = domain::video::nowSeconds();
          job.status = JobStatus::FAILED;
          job.errorCode = "processing_error";
          job.errorMessage = "Result file is outside the output directory";
          outcome = false;
        } else {
          job.completedAt = domain::video::nowSeconds();
          job.status = JobStatus::COMPLETED;
          job.resultPath = videoPath;
          job.outputKey = outputKey;
          outcome = true;
        }
      }
    }
    std::lock_guard<std::mutex> lock(mutex_);
    removeResultLocked(orphanFile);
    return outcome;
  }

  /**
   * Whether a result file a runner reported may be served: the rule complete()
   * applies to a job, for a request that has no job (sync mode). Inside the
   * output root (when one is set); `mock://` results are not files.
   */
  bool isResultPathAllowed(const std::string& path) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return resultPathAllowed(path);
  }

  /** A failed S3 upload leaves the local video as the only copy. Mark the
   *  job failed if that copy is gone. Polls and downloads check one job,
   *  listings check all jobs. Returns true if any job changed state. */
  bool markJobsWithLostOutput(std::optional<uint32_t> taskId = std::nullopt) {
    std::vector<LocalFallback> candidates;
    std::filesystem::path root;
    std::optional<DirectoryId> rootId;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      auto it = taskId ? jobs_.find(*taskId) : jobs_.begin();
      for (; it != jobs_.end(); ++it) {
        const auto& job = it->second;
        if (job.status == JobStatus::COMPLETED && job.outputKey.empty() &&
            !job.resultPath.empty() &&
            job.resultPath.rfind("mock://", 0) != 0) {
          candidates.push_back({it->first, job.uuid, job.resultPath});
        }
        if (taskId) break;
      }
      if (candidates.empty()) return false;
      root = outputRoot_;
      rootId = outputRootId;
    }

    bool changed = false;
    for (const auto& file : candidates) {
      if (!isLocalOutputMissing(file.path, root, rootId)) continue;
      // The job may have been deleted or replaced during the filesystem check.
      std::unique_lock<std::mutex> lock(mutex_);
      if (root != outputRoot_ || rootId != outputRootId) break;
      auto it = jobs_.find(file.id);
      if (it == jobs_.end()) continue;
      auto& job = it->second;
      if (job.uuid != file.uuid || job.status != JobStatus::COMPLETED ||
          job.resultPath != file.path || !job.outputKey.empty()) {
        continue;
      }
      // Keep completedAt for the original expiry. Forget the path so cleanup
      // cannot remove a different file later created at the same location.
      job.status = JobStatus::FAILED;
      job.errorCode = "output_lost";
      job.errorMessage = "Generation output is no longer available";
      job.resultPath.clear();
      lock.unlock();
      std::fprintf(stderr,
                   "[VideoJobStore] Task %u: output_lost, local fallback is "
                   "missing after upload failure\n",
                   file.id);
      changed = true;
    }
    return changed;
  }

  std::optional<Json::Value> get(uint32_t taskId) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(taskId);
    if (it == jobs_.end()) return std::nullopt;
    return it->second.toPublicJson();
  }

  Json::Value list() const {
    std::lock_guard<std::mutex> lock(mutex_);
    Json::Value arr(Json::arrayValue);
    for (const auto& [id, job] : jobs_) {
      arr.append(job.toPublicJson());
    }
    return arr;
  }

  /** Path of the mp4 only for COMPLETED jobs (Python get_job_result_path). */
  std::optional<std::string> resultPath(uint32_t taskId) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(taskId);
    if (it == jobs_.end() || it->second.status != JobStatus::COMPLETED ||
        it->second.resultPath.empty()) {
      return std::nullopt;
    }
    return it->second.resultPath;
  }

  /** Output store key of a COMPLETED job that was published. */
  std::optional<std::string> outputKey(uint32_t taskId) const {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(taskId);
    if (it == jobs_.end() || it->second.status != JobStatus::COMPLETED ||
        it->second.outputKey.empty()) {
      return std::nullopt;
    }
    return it->second.outputKey;
  }

  /**
   * Cancels a non-terminal job. nullopt = unknown or already terminal.
   * The device cannot be interrupted mid-denoise, so a running job becomes
   * CANCELLING and turns CANCELLED once the worker returns (result dropped).
   * A still-queued job is CANCELLED right away; its worker result, when it
   * eventually arrives, is dropped the same way.
   */
  std::optional<Json::Value> cancel(uint32_t taskId) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(taskId);
    if (it == jobs_.end() || domain::video::isTerminal(it->second.status) ||
        it->second.status == JobStatus::CANCELLING) {
      return std::nullopt;
    }
    auto& job = it->second;
    if (job.status == JobStatus::QUEUED) {
      job.status = JobStatus::CANCELLED;
      job.completedAt = domain::video::nowSeconds();
    } else {
      job.status = JobStatus::CANCELLING;
    }
    return job.toPublicJson();
  }

  /**
   * Removes a terminal job and its result. Returns false if unknown; throws
   * JobStillActiveException while queued / running / cancelling. A late
   * worker result for an already removed job is dropped by complete().
   */
  bool remove(uint32_t taskId) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = jobs_.find(taskId);
    if (it == jobs_.end()) return false;
    const auto& job = it->second;
    if (!domain::video::isTerminal(job.status)) throw JobStillActiveException{};
    removeResultLocked(job.resultPath);
    byUuid_.erase(job.uuid);
    jobs_.erase(it);
    return true;
  }

 private:
  static std::optional<DirectoryId> directoryId(
      const std::filesystem::path& path) {
    struct stat info{};
    if (::stat(path.c_str(), &info) != 0 || !S_ISDIR(info.st_mode)) {
      return std::nullopt;
    }
    return DirectoryId{info.st_dev, info.st_ino};
  }

  static bool isLocalOutputMissing(const std::string& path,
                                   const std::filesystem::path& root,
                                   const std::optional<DirectoryId>& rootId) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (fs::status(path, ec).type() != fs::file_type::not_found) return false;
    if (root.empty()) return true;  // No configured output directory in tests.

    // An unmounted volume can expose an empty directory at the same path.
    // Only trust a missing clip on the original volume. Check the clip again
    // in case the mount returned between the two lookups.
    const auto current = directoryId(root);
    if (!current || (rootId && current != rootId)) return false;
    return fs::status(path, ec).type() == fs::file_type::not_found &&
           directoryId(root) == current;
  }

  void evictExpiredLocked() {
    if (retentionSeconds_ <= 0) return;
    const int64_t cutoff = domain::video::nowSeconds() - retentionSeconds_;
    for (auto it = jobs_.begin(); it != jobs_.end();) {
      const auto& job = it->second;
      if (domain::video::isTerminal(job.status) && job.completedAt != 0 &&
          job.completedAt < cutoff) {
        removeResultLocked(job.resultPath);
        byUuid_.erase(job.uuid);
        it = jobs_.erase(it);
      } else {
        ++it;
      }
    }
  }

  size_t activeCountLocked() const {
    return static_cast<size_t>(
        std::count_if(jobs_.begin(), jobs_.end(), [](const auto& kv) {
          return !domain::video::isTerminal(kv.second.status);
        }));
  }

  /** True when a result path may be stored: inside the output root (when one
   *  is set). `mock://` results are not files. Caller holds mutex_. */
  bool resultPathAllowed(const std::string& path) const {
    if (path.empty() || path.rfind("mock://", 0) == 0) return true;
    return outputRoot_.empty() || utils::isInsideDir(path, outputRoot_);
  }

  /**
   * Deletes a job's result file like Python `_delete_result_path`: only inside
   * the output root (when one is set). Caller holds mutex_.
   */
  void removeResultLocked(const std::string& path) const {
    if (path.empty() || path.rfind("mock://", 0) == 0) return;
    if (!outputRoot_.empty() && !utils::isInsideDir(path, outputRoot_)) {
      std::fprintf(stderr,
                   "[VideoJobStore] Refusing to delete '%s': outside result "
                   "dir '%s'\n",
                   path.c_str(), outputRoot_.string().c_str());
      return;
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
  }

  mutable std::mutex mutex_;
  std::map<uint32_t, domain::video::VideoJob> jobs_;
  std::map<std::string, uint32_t> byUuid_;
  size_t maxJobs_;
  int64_t retentionSeconds_;
  std::optional<DirectoryId> outputRootId;
  std::filesystem::path outputRoot_;  // empty = no restriction
};

}  // namespace tt::services
