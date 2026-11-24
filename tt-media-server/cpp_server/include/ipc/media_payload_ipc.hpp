// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <cstdint>
#include <istream>
#include <memory>
#include <ostream>
#include <string>
#include <utility>
#include <vector>

#include "config/settings.hpp"
#include "ipc/boost/boost_memory_queue.hpp"
#include "ipc/serialization.hpp"

namespace tt::ipc::media_payload {

namespace ser = tt::ipc::serialization;

/** Error text a worker reports for a task it skipped because the client
 *  cancelled it while it was still waiting in the task queue. */
inline constexpr const char* kCancelledBeforeStartError =
    "cancelled before start";

/** Marker file the service drops next to `request-<id>.json` when a job is
 *  cancelled. A worker checks for it right after popping a task, so a task
 *  that is cancelled while queued never touches the device. */
inline std::string cancelMarkerPath(const std::string& requestPath,
                                    uint32_t taskId) {
  if (requestPath.empty()) return {};
  const auto sep = requestPath.find_last_of('/');
  const std::string dir =
      sep == std::string::npos ? std::string() : requestPath.substr(0, sep + 1);
  return dir + "cancel-" + std::to_string(taskId);
}

struct MediaPayloadTask {
  uint32_t task_id = 0;
  uint32_t flags = 0;
  std::string request_path;
  std::string response_path;

  static constexpr uint32_t FLAG_DONE = 1;
  /** Canary-monitor probe: the worker answers it with the runner's health
   *  check instead of running the model, sends no CLAIMED and reads no
   *  request file. FLAG_CANARY_DEEP asks for the deep (device) check. */
  static constexpr uint32_t FLAG_CANARY = 2;
  static constexpr uint32_t FLAG_CANARY_DEEP = 4;

  bool isDone() const { return (flags & FLAG_DONE) != 0; }
  bool isCanary() const { return (flags & FLAG_CANARY) != 0; }
  bool isDeepCanary() const { return (flags & FLAG_CANARY_DEEP) != 0; }

  static MediaPayloadTask done() {
    MediaPayloadTask task;
    task.flags = FLAG_DONE;
    return task;
  }

  static MediaPayloadTask canary(uint32_t taskId, bool deep) {
    MediaPayloadTask task;
    task.task_id = taskId;
    task.flags = FLAG_CANARY | (deep ? FLAG_CANARY_DEEP : 0U);
    return task;
  }

  void serialize(std::ostream& os) const {
    os.write(reinterpret_cast<const char*>(&task_id), sizeof(task_id));
    os.write(reinterpret_cast<const char*>(&flags), sizeof(flags));
    ser::writeString(os, request_path);
    ser::writeString(os, response_path);
  }

  static MediaPayloadTask deserialize(std::istream& is) {
    MediaPayloadTask task;
    is.read(reinterpret_cast<char*>(&task.task_id), sizeof(task.task_id));
    is.read(reinterpret_cast<char*>(&task.flags), sizeof(task.flags));
    task.request_path = ser::readString(is);
    task.response_path = ser::readString(is);
    return task;
  }
};

struct MediaPayloadResult {
  uint32_t task_id = 0;
  uint32_t flags = 0;
  double generation_time_seconds = 0.0;
  std::string response_path;
  std::string error;

  static constexpr uint32_t FLAG_DONE = 1;
  static constexpr uint32_t FLAG_CLAIMED = 2;
  /** Answer to a canary probe; `error` is empty when the check passed. */
  static constexpr uint32_t FLAG_CANARY = 4;

  uint32_t getTaskId() const { return task_id; }

  bool isDone() const { return (flags & FLAG_DONE) != 0; }

  bool isClaimed() const { return (flags & FLAG_CLAIMED) != 0; }

  bool isCanary() const { return (flags & FLAG_CANARY) != 0; }

  static MediaPayloadResult canaryReply(uint32_t taskId, std::string error) {
    MediaPayloadResult result;
    result.task_id = taskId;
    result.flags = FLAG_CANARY;
    result.error = std::move(error);
    return result;
  }

  static MediaPayloadResult done() {
    MediaPayloadResult result;
    result.flags = FLAG_DONE;
    return result;
  }

  static MediaPayloadResult claimed(uint32_t taskId) {
    MediaPayloadResult result;
    result.task_id = taskId;
    result.flags = FLAG_CLAIMED;
    return result;
  }

  void serialize(std::ostream& os) const {
    os.write(reinterpret_cast<const char*>(&task_id), sizeof(task_id));
    os.write(reinterpret_cast<const char*>(&flags), sizeof(flags));
    os.write(reinterpret_cast<const char*>(&generation_time_seconds),
             sizeof(generation_time_seconds));
    ser::writeString(os, response_path);
    ser::writeString(os, error);
  }

  static MediaPayloadResult deserialize(std::istream& is) {
    MediaPayloadResult result;
    is.read(reinterpret_cast<char*>(&result.task_id), sizeof(result.task_id));
    is.read(reinterpret_cast<char*>(&result.flags), sizeof(result.flags));
    is.read(reinterpret_cast<char*>(&result.generation_time_seconds),
            sizeof(result.generation_time_seconds));
    result.response_path = ser::readString(is);
    result.error = ser::readString(is);
    return result;
  }
};

class MediaPayloadTaskQueue {
 public:
  using Queue = boost::MemoryQueue<MediaPayloadTask, 8192>;

  MediaPayloadTaskQueue(const std::string& name, int capacity)
      : queue(std::make_unique<Queue>(name, capacity)) {}

  explicit MediaPayloadTaskQueue(const std::string& name)
      : queue(Queue::openExisting(name)) {}

  void push(const MediaPayloadTask& task) { queue->push(task); }
  bool tryPush(const MediaPayloadTask& task) { return queue->tryPush(task); }

  bool tryPop(MediaPayloadTask& out) { return queue->tryPop(out); }

  void receive(MediaPayloadTask& out) { queue->receive(out); }

  bool timedReceive(MediaPayloadTask& out, unsigned timeoutMs) {
    return queue->timedReceive(out, timeoutMs);
  }

  bool empty() const { return queue->empty(); }

  void remove() { queue->remove(); }

 private:
  std::unique_ptr<Queue> queue;
};

class MediaPayloadResultQueue {
 public:
  using Queue = boost::MemoryQueue<MediaPayloadResult, 8192>;

  MediaPayloadResultQueue(const std::string& name, int capacity)
      : queue(std::make_unique<Queue>(name, capacity)) {}

  explicit MediaPayloadResultQueue(const std::string& name)
      : queue(Queue::openExisting(name)) {}

  bool push(const MediaPayloadResult& result) {
    queue->push(result);
    return true;
  }

  bool tryPop(MediaPayloadResult& out) { return queue->tryPop(out); }

  bool blockingPop(MediaPayloadResult& out) {
    queue->receive(out);
    return !out.isDone();
  }

  void shutdown() { queue->push(MediaPayloadResult::done()); }

  void remove() { queue->remove(); }

 private:
  std::unique_ptr<Queue> queue;
};

class MediaPayloadQueueSet {
 public:
  using TaskType = MediaPayloadTask;
  using ResultType = MediaPayloadResult;

  std::shared_ptr<MediaPayloadTaskQueue> taskQueue;
  std::vector<std::shared_ptr<MediaPayloadResultQueue>> resultQueues;

  /** `extraTaskSlots`: task-queue slots on top of MAX_QUEUE_SIZE, for
   *  messages that are not requests (the video service keeps one for its
   *  canary probe, so a probe can never make a real request's push block). */
  explicit MediaPayloadQueueSet(int numWorkers, int extraTaskSlots = 0) {
    taskQueue = std::make_shared<MediaPayloadTaskQueue>(
        tt::config::ttMediaTaskQueueName(),
        static_cast<int>(tt::config::maxQueueSize()) + extraTaskSlots);
    resultQueues.reserve(numWorkers);
    for (int i = 0; i < numWorkers; ++i) {
      resultQueues.emplace_back(std::make_shared<MediaPayloadResultQueue>(
          std::string(tt::config::ttMediaResultQueueName()) + std::to_string(i),
          static_cast<int>(tt::config::resultQueueCapacity())));
    }
  }

  ~MediaPayloadQueueSet() { clear(); }

  void clear() {
    if (taskQueue) {
      taskQueue->remove();
      taskQueue.reset();
    }
    for (auto& queue : resultQueues) {
      queue->shutdown();
      queue->remove();
    }
    resultQueues.clear();
  }

  MediaPayloadQueueSet(const MediaPayloadQueueSet&) = delete;
  MediaPayloadQueueSet& operator=(const MediaPayloadQueueSet&) = delete;

  MediaPayloadQueueSet(MediaPayloadQueueSet&&) = default;
  MediaPayloadQueueSet& operator=(MediaPayloadQueueSet&&) = default;
};

}  // namespace tt::ipc::media_payload
