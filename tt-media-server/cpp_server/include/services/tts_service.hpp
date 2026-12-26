// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "config/runner_config.hpp"
#include "domain/tts/tts_types.hpp"
#include "ipc/tts_ipc.hpp"
#include "runtime/worker/worker_manager.hpp"
#include "services/request_pipeline.hpp"
#include "services/tts_cancel_forwarder.hpp"
#include "services/tts_piece_router.hpp"
#include "services/tts_request_preprocessor.hpp"
#include "utils/tts_traffic_log.hpp"

namespace tt::services {

/** API-facing lifecycle owner for TTS generation requests. */
class TtsService : public IService {
 public:
  // Called on the audio drain thread; it may take the event's samples.
  using StreamCallback = std::function<void(domain::tts::TtsEvent&&)>;

  TtsService(config::TtsConfig config,
             std::unique_ptr<tt::worker::WorkerManager> workerManager,
             std::unique_ptr<tt::ipc::tts::TtsQueueSet> queueManager);
  ~TtsService() override;

  void start() override;
  void stop() override;
  bool isModelReady() const override;
  SystemStatus getSystemStatus() const override;
  std::string runnerInUse() const override;
  uint32_t outputSampleRateHz() const;
  uint16_t outputChannels() const;

  bool generate(domain::tts::TtsRequest request, StreamCallback callback);
  void cancel(uint32_t taskId);

 private:
  size_t capacityLimit() const;
  size_t currentQueueSize() const;
  domain::tts::TtsTask prepareTask(const domain::tts::TtsRequest& request);
  bool generatePieces(const domain::tts::TtsRequest& request,
                      std::vector<std::string> pieceTexts,
                      StreamCallback callback,
                      utils::tts_traffic::ArrivalInfo& arrival);
  // tryPush on the task queue; logs and rethrows what the queue throws.
  bool pushTask(const domain::tts::TtsTask& task);
  // Pushes the first task of a request that was just admitted. A request
  // the queue does not take gives its place back and gets an exception:
  // QueueFullException for a full queue, std::invalid_argument for a task
  // larger than a queue message.
  void pushAdmitted(uint32_t requestId, const domain::tts::TtsTask& task);

  void audioLoop(size_t workerIndex);
  bool deliverEvent(uint32_t taskId, domain::tts::TtsEvent event);
  // A final from a worker: ends the request, or moves a split stream on.
  void finishRequest(uint32_t taskId, domain::tts::TtsFinishReason reason);
  // Answers the client and frees the request's place. piecesNoAudio: pieces
  // of a split text that gave no audio, for the request's traffic record.
  void endRequest(uint32_t taskId, domain::tts::TtsFinishReason reason,
                  uint32_t piecesNoAudio = 0);

  config::TtsConfig ttsConfig;
  std::unique_ptr<tt::worker::WorkerManager> workerManager;
  std::unique_ptr<tt::ipc::tts::TtsQueueSet> queueManager;
  TtsRequestPreprocessor requestPreprocessor;
  mutable std::mutex mutex;
  std::unordered_map<uint32_t, StreamCallback> callbacks;
  std::vector<std::thread> audioThreads;
  // Cancels that did not fit in a worker's cancel queue wait here; retried
  // by the audio threads and by each new cancel.
  std::unique_ptr<TtsCancelForwarder> cancelForwarder;
  // Pieces of split texts (TTS_SPLIT_CHARS); null when splitting is off.
  std::unique_ptr<TtsPieceRouter> pieceRouter;
  std::atomic<bool> running{false};
};

}  // namespace tt::services
