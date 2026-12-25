// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <drogon/drogon.h>
#include <trantor/net/EventLoop.h>
#include <trantor/net/TcpConnection.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "api/response_writer/tts_response_gate.hpp"
#include "domain/tts/tts_types.hpp"
#include "utils/tts_delivery_lag.hpp"

namespace tt::api {

struct StreamingWavResponseWriterParams {
  uint32_t task_id = 0;
  uint32_t sampleRateHz = 0;
  uint16_t channels = 0;
  std::function<void(uint32_t)> onCancelRequest;
  // The request's connection, to cut a stream short without the chunked
  // terminator (see TtsResponseGate::End::Drop).
  std::weak_ptr<trantor::TcpConnection> connection;
};

/**
 * Binary response writer for TTS audio/wav streams. The status line waits for
 * the first audio (TtsResponseGate): a request that ends before any audio is
 * answered with an error status, never a 200 with an empty WAV.
 */
class StreamingWavResponseWriter
    : public std::enable_shared_from_this<StreamingWavResponseWriter> {
 public:
  static std::shared_ptr<StreamingWavResponseWriter> create(
      trantor::EventLoop* loop, StreamingWavResponseWriterParams params);

  /**
   * Hands over the HTTP callback. Call on the writer's event loop, right after
   * the request was accepted: events are handled on that loop, so none can run
   * before this returns.
   */
  void start(std::function<void(const drogon::HttpResponsePtr&)> respond);
  /**
   * Called from the service's audio drain thread. Takes the chunk's samples
   * and queues them; the PCM16 conversion runs on the writer's event loop.
   */
  void handleEvent(tt::domain::tts::TtsEvent&& event);

 private:
  StreamingWavResponseWriter(trantor::EventLoop* loop,
                             StreamingWavResponseWriterParams params);

  drogon::HttpResponsePtr buildResponse();
  void onAudioInLoop(const std::vector<uint16_t>& samplesBf16, uint64_t emitUs);
  // Counts one chunk handed to the connection for the delivery-lag meter.
  void noteHanded(uint64_t emitUs, std::size_t samples);
  void onFinishInLoop(tt::domain::tts::TtsFinishReason reason);
  void abort();

  trantor::EventLoop* loop;
  StreamingWavResponseWriterParams params;
  std::function<void(const drogon::HttpResponsePtr&)> respond;
  TtsResponseGate gate;  // event loop only
  std::shared_ptr<drogon::ResponseStreamPtr> streamPtr =
      std::make_shared<drogon::ResponseStreamPtr>();
  std::shared_ptr<std::vector<std::string>> earlyBuffer =
      std::make_shared<std::vector<std::string>>();
  // Emit time and sample count of each earlyBuffer entry. Event loop only.
  std::vector<std::pair<uint64_t, std::size_t>> earlyMeta;
  tt::utils::TtsPlaybackClock playback;  // event loop only
  std::atomic<bool> done{false};
};

}  // namespace tt::api
