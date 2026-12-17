// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "runtime/dit/dit_multihost.hpp"

#include <unistd.h>

#include <cstdio>
#include <cstdlib>

#include "utils/logger.hpp"

namespace tt::dit {

namespace {
constexpr char K_RUN_TAG = 'R';
constexpr char K_SHUTDOWN_TAG = 'S';
constexpr char K_CANARY_TAG = 'C';
}  // namespace

std::string encodeCanary(const CanaryProbe& probe) {
  return std::string(1, K_CANARY_TAG) + (probe.deep ? "D" : "S") +
         std::to_string(probe.seed);
}

bool isCanary(const std::string& message) {
  return !message.empty() && message[0] == K_CANARY_TAG;
}

CanaryProbe decodeCanary(const std::string& message) {
  if (message.size() < 3 || message[0] != K_CANARY_TAG ||
      (message[1] != 'D' && message[1] != 'S')) {
    throw std::invalid_argument("bad canary message from rank 0");
  }
  CanaryProbe probe;
  probe.deep = message[1] == 'D';
  probe.seed = std::stoi(message.substr(2));
  return probe;
}

std::string encodeRun(const DiTRequest& request) {
  Json::StreamWriterBuilder writer;
  writer["indentation"] = "";
  std::string message(1, K_RUN_TAG);
  message += Json::writeString(writer, request.toJson());
  return message;
}

std::string encodeShutdown() { return std::string(1, K_SHUTDOWN_TAG); }

bool isShutdown(const std::string& message) {
  return !message.empty() && message[0] == K_SHUTDOWN_TAG;
}

DiTRequest decodeRun(const std::string& message) {
  if (message.empty() || message[0] != K_RUN_TAG) {
    throw std::invalid_argument("unknown message from rank 0");
  }
  Json::Value json;
  Json::CharReaderBuilder builder;
  std::string errors;
  std::unique_ptr<Json::CharReader> reader(builder.newCharReader());
  if (!reader->parse(message.data() + 1, message.data() + message.size(), &json,
                     &errors)) {
    throw std::invalid_argument("bad run message: " + errors);
  }
  return DiTRequest::fromJson(json);
}

void endJob(const std::string& reason) {
  TT_LOG_ERROR("[DiTMultihost] Rank 0: multi-host job cannot continue: {}",
               reason);
  std::fflush(nullptr);
  ::_exit(1);
}

LockstepRunner::LockstepRunner(std::unique_ptr<IDiTRunner> inner,
                               std::shared_ptr<Comm> comm, FatalHandler onFatal)
    : inner_(std::move(inner)),
      comm_(std::move(comm)),
      onFatal_(std::move(onFatal)) {}

void LockstepRunner::warmup() {
  inner_->warmup();
  // Followers warm up on their own and then wait here, so the worker reports
  // ready only once every rank is warm.
  TT_LOG_INFO("[DiTMultihost] Rank 0: warm, waiting for the other ranks");
  comm_->barrier();
  followersReady_ = true;
  TT_LOG_INFO("[DiTMultihost] Rank 0: all ranks warm");
}

DiTResult LockstepRunner::generate(const DiTRequest& request) {
  std::lock_guard<std::mutex> guard(lock_);
  inner_->validate(request);  // nothing is sent for a request rank 0 refuses
  try {
    comm_->broadcast(encodeRun(request));
  } catch (const std::exception& e) {
    onFatal_(std::string("broadcast to the other ranks failed: ") + e.what());
    throw;
  }
  try {
    return inner_->generate(request);
  } catch (const RequestError&) {
    throw;
  } catch (const ExportError&) {
    throw;  // the pipeline ran on every rank; only rank 0's export failed
  } catch (const std::exception& e) {
    onFatal_(std::string("run failed: ") + e.what());
    throw;
  }
}

void LockstepRunner::checkAlive() {
  probeAllRanks(CanaryProbe{false, 0}, [] {});
}

void LockstepRunner::checkDevice(int seed) {
  probeAllRanks(CanaryProbe{true, seed},
                [this, seed] { inner_->checkDevice(seed); });
}

// Under the same lock as a request, so the ranks see requests and probes in
// one order. A follower that does not answer (hung, or its device hung) blocks
// this call: the canary monitor's timeout turns that into a miss.
void LockstepRunner::probeAllRanks(const CanaryProbe& probe,
                                   const std::function<void()>& local) {
  std::lock_guard<std::mutex> guard(lock_);
  try {
    comm_->broadcast(encodeCanary(probe));
  } catch (const std::exception& e) {
    onFatal_(std::string("broadcast to the other ranks failed: ") + e.what());
    throw;
  }
  std::string failures;
  try {
    local();
  } catch (const std::exception& e) {
    failures = std::string("rank 0: ") + e.what();
  }
  std::vector<std::string> replies;
  try {
    replies = comm_->collectReplies();
  } catch (const std::exception& e) {
    // Replies of the higher ranks may still be unread on the reply tag, so the
    // ranks are out of step: the same as a failed broadcast.
    onFatal_(std::string("collecting the replies of the other ranks failed: ") +
             e.what());
    throw;
  }
  for (size_t i = 0; i < replies.size(); ++i) {
    if (replies[i] == K_CANARY_OK) continue;
    if (!failures.empty()) failures += "; ";
    failures += "rank " + std::to_string(i + 1) + ": " + replies[i];
  }
  if (!failures.empty()) throw std::runtime_error(failures);
}

void LockstepRunner::close() {
  std::unique_lock<std::mutex> guard(lock_, std::defer_lock);
  // Wait a little for an in-flight request, then close anyway.
  for (int i = 0; i < 50 && !guard.try_lock(); ++i) ::usleep(100'000);
  // Before the warmup barrier the followers are not listening yet; tt-run
  // tears them down when this rank exits.
  if (followersReady_) {
    try {
      comm_->broadcast(encodeShutdown());
    } catch (const std::exception& e) {
      TT_LOG_WARN("[DiTMultihost] Rank 0: failed to send shutdown: {}",
                  e.what());
    }
  }
  inner_->close();
}

void Follower::answerCanary(const CanaryProbe& probe) {
  std::string answer = K_CANARY_OK;
  if (probe.deep) {
    try {
      runner_->checkDevice(probe.seed);
    } catch (const std::exception& e) {
      answer = e.what();
      if (answer.empty() || answer == K_CANARY_OK)
        answer = "device check failed";
      TT_LOG_ERROR("[DiTMultihost] Rank {}: device check failed: {}", rank_,
                   answer);
    }
  }
  comm_->reply(answer);
}

int Follower::run() {
  int status = 0;
  try {
    TT_LOG_INFO("[DiTMultihost] Rank {}: opening mesh", rank_);
    runner_->openDevice();
    TT_LOG_INFO("[DiTMultihost] Rank {}: warming up", rank_);
    runner_->warmup();
    TT_LOG_INFO("[DiTMultihost] Rank {}: warm, waiting for all ranks", rank_);
    comm_->barrier();
    TT_LOG_INFO("[DiTMultihost] Rank {}: following rank 0", rank_);
    for (;;) {
      const std::string message = comm_->receive();
      if (isShutdown(message)) break;
      if (isCanary(message)) {
        answerCanary(decodeCanary(message));
        continue;
      }
      const DiTRequest request = decodeRun(message);
      try {
        runner_->infer(request);
      } catch (const RequestError& e) {
        TT_LOG_ERROR("[DiTMultihost] Rank {}: task {} refused: {}", rank_,
                     request.taskId, e.what());
      }
    }
  } catch (const std::exception& e) {
    TT_LOG_ERROR("[DiTMultihost] Rank {}: fatal error: {}", rank_, e.what());
    status = 1;
  }
  if (status == 0) {
    TT_LOG_INFO("[DiTMultihost] Rank {}: shutdown from rank 0", rank_);
  }
  // Also after a fatal error: release the chips as the normal shutdown does
  // (close() returns at once when the mesh was never opened).
  try {
    runner_->close();
  } catch (const std::exception& e) {
    TT_LOG_WARN("[DiTMultihost] Rank {}: close failed: {}", rank_, e.what());
  }
  return status;
}

}  // namespace tt::dit
