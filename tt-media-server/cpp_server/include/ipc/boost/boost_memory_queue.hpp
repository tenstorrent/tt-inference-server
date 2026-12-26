// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <boost/date_time/posix_time/posix_time_types.hpp>
#include <boost/interprocess/creation_tags.hpp>
#include <boost/interprocess/ipc/message_queue.hpp>
#include <boost/interprocess/streams/bufferstream.hpp>
#include <chrono>
#include <concepts>
#include <cstring>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "config/defaults.hpp"
#include "domain/manage_memory.hpp"
#include "ipc/interface/memory_queue.hpp"
#include "utils/logger.hpp"

namespace tt::ipc::boost {

namespace bi_ipc = ::boost::interprocess;

template <typename T>
concept Serializable =
    requires(const T& t, std::ostream& os, std::istream& is) {
      { t.serialize(os) } -> std::same_as<void>;
      { T::deserialize(is) } -> std::convertible_to<T>;
    };

template <typename T>
concept IpcSerializable = Serializable<T> || (std::is_trivially_copyable_v<T> &&
                                              !std::is_pointer_v<T>);

/**
 * Generic Boost.Interprocess message queue.
 *
 * Supports two message flavours at compile time:
 *   - Serializable types: use serialize(ostream) / static deserialize(istream).
 *   - Trivially-copyable types (uint32_t, int64_t, ...): raw memcpy, no
 *     stream overhead.
 */
template <IpcSerializable MsgType, size_t MaxMsgSize>
class MemoryQueue {
 public:
  static constexpr size_t MAX_MSG_SIZE = MaxMsgSize;

  /** Create a new queue (main process). Removes any stale shm left by a
   *  previous process that crashed without cleanup. Falls back to
   *  open_only + drain if removal is not possible (e.g. race with
   *  another process, container permission issues). */
  MemoryQueue(const std::string& name, int capacity,
              size_t maxMsgSize = MAX_MSG_SIZE)
      : name_(name) {
    if (maxMsgSize == 0) maxMsgSize = MAX_MSG_SIZE;
    bi_ipc::message_queue::remove(name.c_str());
    try {
      queue_ = std::make_unique<bi_ipc::message_queue>(
          bi_ipc::create_only, name.c_str(), capacity, maxMsgSize);
      max_msg_size_ = queue_->get_max_msg_size();
    } catch (const bi_ipc::interprocess_exception&) {
      TT_LOG_WARN(
          "[ipc::boost::MemoryQueue] '{}' still exists after remove, "
          "opening existing queue and draining",
          name);
      queue_ = std::make_unique<bi_ipc::message_queue>(bi_ipc::open_only,
                                                       name.c_str());
      max_msg_size_ = queue_->get_max_msg_size();
      drain();
    }
  }

  /** Open an existing queue (worker process). */
  static std::unique_ptr<MemoryQueue> openExisting(const std::string& name) {
    try {
      return std::unique_ptr<MemoryQueue>(new MemoryQueue(name));
    } catch (const bi_ipc::interprocess_exception& e) {
      TT_LOG_ERROR(
          "[ipc::boost::MemoryQueue] Failed to open existing queue: {}", name);
      throw std::runtime_error("Failed to open existing queue: " + name + " " +
                               std::to_string(errno) + " " + e.what());
    }
  }

  ~MemoryQueue() {
    try {
      queue_.reset();
    } catch (const bi_ipc::interprocess_exception&) {
    }
  }

  MemoryQueue(const MemoryQueue&) = delete;
  MemoryQueue& operator=(const MemoryQueue&) = delete;

  // -- push (non-blocking, may block if queue is full) ----------------------

  void push(const MsgType& msg, unsigned int priority = 0) {
    if constexpr (Serializable<MsgType>) {
      auto& buf = sendBuffer();
      bi_ipc::obufferstream stream(buf.data(), buf.size());
      msg.serialize(stream);
      queue_->send(buf.data(), stream.tellp(), priority);
    } else {
      queue_->send(reinterpret_cast<const char*>(&msg), sizeof(MsgType),
                   priority);
    }
  }

  bool tryPush(const MsgType& msg, unsigned int priority = 0) {
    if constexpr (Serializable<MsgType>) {
      auto& buf = sendBuffer();
      bi_ipc::obufferstream stream(buf.data(), buf.size());
      msg.serialize(stream);
      return queue_->try_send(buf.data(), stream.tellp(), priority);
    } else {
      return queue_->try_send(reinterpret_cast<const char*>(&msg),
                              sizeof(MsgType), priority);
    }
  }

  // -- pop (non-blocking) ---------------------------------------------------

  bool tryPop(MsgType& out) {
    bi_ipc::message_queue::size_type recv_size = 0;
    unsigned int priority = 0;
    if constexpr (Serializable<MsgType>) {
      auto& buf = recvBuffer();
      if (!queue_->try_receive(buf.data(), buf.size(), recv_size, priority))
        return false;
      bi_ipc::ibufferstream stream(buf.data(), recv_size);
      out = MsgType::deserialize(stream);
    } else {
      if (!queue_->try_receive(reinterpret_cast<char*>(&out), sizeof(MsgType),
                               recv_size, priority))
        return false;
    }
    return true;
  }

  // -- receive (blocking) ---------------------------------------------------

  void receive(MsgType& out) {
    bi_ipc::message_queue::size_type recv_size = 0;
    unsigned int priority = 0;
    if constexpr (Serializable<MsgType>) {
      auto& buf = recvBuffer();
      queue_->receive(buf.data(), buf.size(), recv_size, priority);
      bi_ipc::ibufferstream stream(buf.data(), recv_size);
      out = MsgType::deserialize(stream);
    } else {
      queue_->receive(reinterpret_cast<char*>(&out), sizeof(MsgType), recv_size,
                      priority);
    }
  }

  // -- receive (blocking, for a limited time) -------------------------------

  /** Waits up to `timeout` for a message. False when none came. */
  bool timedReceive(MsgType& out, std::chrono::microseconds timeout) {
    // The queue takes an absolute UTC time.
    const ::boost::posix_time::ptime deadline =
        ::boost::posix_time::microsec_clock::universal_time() +
        ::boost::posix_time::microseconds(timeout.count());
    bi_ipc::message_queue::size_type recv_size = 0;
    unsigned int priority = 0;
    if constexpr (Serializable<MsgType>) {
      auto& buf = recvBuffer();
      if (!queue_->timed_receive(buf.data(), buf.size(), recv_size, priority,
                                 deadline))
        return false;
      bi_ipc::ibufferstream stream(buf.data(), recv_size);
      out = MsgType::deserialize(stream);
    } else {
      if (!queue_->timed_receive(reinterpret_cast<char*>(&out), sizeof(MsgType),
                                 recv_size, priority, deadline))
        return false;
    }
    return true;
  }

  // -- drain ----------------------------------------------------------------

  void tryPopAll(std::vector<MsgType>& out) {
    MsgType msg{};
    while (tryPop(msg)) {
      out.push_back(std::move(msg));
    }
  }

  // -- queries --------------------------------------------------------------

  bool empty() const { return queue_->get_num_msg() == 0; }
  size_t size() const { return queue_->get_num_msg(); }

  // -- cleanup --------------------------------------------------------------

  void remove() { remove(name_); }

  static void remove(const std::string& name) {
    bi_ipc::message_queue::remove(name.c_str());
  }

 private:
  std::vector<char>& sendBuffer() const {
    thread_local std::vector<char> buf;
    if (buf.size() < max_msg_size_) buf.resize(max_msg_size_);
    return buf;
  }

  std::vector<char>& recvBuffer() const {
    thread_local std::vector<char> buf;
    if (buf.size() < max_msg_size_) buf.resize(max_msg_size_);
    return buf;
  }

  void drain() {
    auto& buf = recvBuffer();
    bi_ipc::message_queue::size_type recv_size = 0;
    unsigned int priority = 0;
    while (queue_->try_receive(buf.data(), buf.size(), recv_size, priority)) {
    }
  }

  explicit MemoryQueue(const std::string& name) : name_(name) {
    queue_ = std::make_unique<bi_ipc::message_queue>(bi_ipc::open_only,
                                                     name.c_str());
    max_msg_size_ = queue_->get_max_msg_size();
  }

  std::string name_;
  size_t max_msg_size_ = MAX_MSG_SIZE;
  std::unique_ptr<bi_ipc::message_queue> queue_;
};

using MemoryRequestQueue =
    MemoryQueue<tt::domain::ManageMemoryTask,
                tt::config::defaults::MEMORY_REQUEST_MAX_MSG_SIZE>;
using MemoryResultQueue =
    MemoryQueue<tt::domain::ManageMemoryResult,
                tt::config::defaults::MEMORY_RESULT_MAX_MSG_SIZE>;

class SharedMemoryRequestQueue : public tt::ipc::IMemoryRequestQueue {
 public:
  explicit SharedMemoryRequestQueue(const std::string& name)
      : queue(MemoryRequestQueue::openExisting(name)) {}

  void push(const tt::domain::ManageMemoryTask& task) override {
    queue->push(task);
  }

  bool tryPop(tt::domain::ManageMemoryTask& out) override {
    return queue->tryPop(out);
  }

 private:
  std::unique_ptr<MemoryRequestQueue> queue;
};

class SharedMemoryResultQueue : public tt::ipc::IMemoryResultQueue {
 public:
  explicit SharedMemoryResultQueue(const std::string& name)
      : queue(MemoryResultQueue::openExisting(name)) {}

  void push(const tt::domain::ManageMemoryResult& result) override {
    queue->push(result);
  }

  bool waitPop(tt::domain::ManageMemoryResult& out) override {
    queue->receive(out);
    return true;
  }

 private:
  std::unique_ptr<MemoryResultQueue> queue;
};

}  // namespace tt::ipc::boost
