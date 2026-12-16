// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <condition_variable>
#include <exception>
#include <cstddef>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tt::utils {

// A fixed set of objects built once, up front, and lent to one caller at a
// time. For objects that are slow to build and not safe to share between
// threads, like a tokenizer: building one per thread on first use puts the
// build on the first request each thread serves.
template <typename T>
class LeasePool {
 public:
  class Lease {
   public:
    Lease(LeasePool* pool, T* item) : pool_(pool), item_(item) {}
    Lease(Lease&& other) noexcept
        : pool_(std::exchange(other.pool_, nullptr)),
          item_(std::exchange(other.item_, nullptr)) {}
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease& operator=(Lease&&) = delete;
    ~Lease() {
      if (pool_ != nullptr) {
        pool_->giveBack(item_);
      }
    }
    T& operator*() const { return *item_; }
    T* operator->() const { return item_; }

   private:
    LeasePool* pool_;
    T* item_;
  };

  // Builds all `size` objects now, each on its own thread, and returns when
  // all are built. `make` is called from several threads at once. If a build
  // throws, the constructor rethrows the first failure after every build ended.
  LeasePool(size_t size, const std::function<std::unique_ptr<T>()>& make) {
    if (size == 0) {
      throw std::invalid_argument("LeasePool size must be > 0");
    }
    std::vector<std::future<std::unique_ptr<T>>> builds;
    builds.reserve(size);
    for (size_t i = 0; i < size; ++i) {
      builds.push_back(std::async(std::launch::async, make));
    }
    std::exception_ptr failure;
    items_.reserve(size);
    free_.reserve(size);
    for (auto& build : builds) {
      try {
        items_.push_back(build.get());
        free_.push_back(items_.back().get());
      } catch (...) {
        if (!failure) {
          failure = std::current_exception();
        }
      }
    }
    if (failure) {
      std::rethrow_exception(failure);
    }
  }

  // Waits until an object is free.
  Lease acquire() {
    std::unique_lock<std::mutex> lock(mutex_);
    available_.wait(lock, [this] { return !free_.empty(); });
    T* item = free_.back();
    free_.pop_back();
    return Lease(this, item);
  }

  size_t size() const { return items_.size(); }

 private:
  void giveBack(T* item) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      free_.push_back(item);
    }
    available_.notify_one();
  }

  std::vector<std::unique_ptr<T>> items_;
  std::vector<T*> free_;
  std::mutex mutex_;
  std::condition_variable available_;
};

}  // namespace tt::utils
