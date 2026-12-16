// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "domain/tts/tts_types.hpp"

namespace tt::runners::blaze::tts_scheduler {

constexpr uint32_t INVALID_SLOT = UINT32_MAX;

enum class RequestType {
  ALLOCATE,
  SUBMIT,
  CONTINUE,
  STOP,
  EVICT,
};

struct SchedulerRequest {
  RequestType type = RequestType::ALLOCATE;
  uint32_t requestId = 0;
  uint32_t taskId = 0;
  uint32_t slotId = INVALID_SLOT;
  // ALLOCATE only: the prompt's voice prefix (the audio-prompt block), empty
  // without speech IDs. The engine uses it to pick a slot that already holds
  // this voice when TTS_PREFIX_REUSE=2 and ignores it otherwise.
  std::vector<uint32_t> prefixTokens;
};

struct GenerationParams {
  uint32_t maxNewTokens = 0;
  bool ignoreEos = false;
  std::vector<uint32_t> stopTokens;
  // Speech sampling. The TTS API exposes no per-request sampling, so these are
  // filled from TtsConfig for every request; they ride here rather than on the
  // scheduler params because the engine takes sampling per submit.
  float temperature = 0.0F;  // 0 = leave the engine default alone
  float topP = 0.0F;
  uint32_t topK = 0;
  // Identity defaults (no penalty); always forwarded, unlike the 0-sentinel
  // fields above, because the identity is also the engine's default.
  float repetitionPenalty = 1.0F;
  float frequencyPenalty = 0.0F;
};

struct TtsSubmit {
  uint32_t requestId = 0;
  uint32_t taskId = 0;
  uint32_t slotId = INVALID_SLOT;
  std::vector<uint32_t> promptTokens;
  GenerationParams generation;
};

struct SchedulerResponse {
  RequestType type = RequestType::ALLOCATE;
  uint32_t requestId = 0;
  uint32_t taskId = 0;
  uint32_t slotId = INVALID_SLOT;
  int32_t errorCode = 0;
  std::string error;
};

struct TokenOutput {
  uint32_t requestId = 0;
  uint32_t taskId = 0;
  uint32_t slotId = INVALID_SLOT;
  uint32_t tokenId = 0;
  bool final = false;
};

struct AudioOutput {
  uint32_t requestId = 0;
  uint32_t taskId = 0;
  uint32_t slotId = INVALID_SLOT;
  uint32_t chunkIndex = 0;
  std::vector<uint16_t> samplesBf16;
  uint32_t sampleRateHz = 0;
  uint16_t channels = 0;
  uint64_t emitUs = 0;  // see domain::tts::TtsAudioChunk::emitUs
  bool last = false;
  domain::tts::TtsFinishReason finishReason =
      domain::tts::TtsFinishReason::Completed;
  std::string error;
};

struct VoiceEncodeRequest {
  uint32_t requestId = 0;
  std::vector<int16_t> wavPcm;
};

enum class VoiceEncodeStatus : uint8_t {
  Completed,
  Cancelled,
  Error,
};

struct VoiceEncodeResult {
  uint32_t requestId = 0;
  std::vector<uint32_t> speechIds;
  VoiceEncodeStatus status = VoiceEncodeStatus::Error;
};

class ITtsScheduler {
 public:
  virtual ~ITtsScheduler() = default;
  virtual void start() = 0;
  virtual void stop() = 0;
  virtual bool pushRequest(const SchedulerRequest& request) = 0;
  virtual bool submit(const TtsSubmit& request) = 0;
  virtual bool tryPopResponse(SchedulerResponse& response) = 0;
  virtual bool tryPopToken(TokenOutput& output) = 0;
  virtual bool tryPopAudio(AudioOutput& output) = 0;
  virtual bool enqueueVoiceEncode(VoiceEncodeRequest request) = 0;
  virtual bool tryPopVoiceEncodeResult(VoiceEncodeResult& result) = 0;
};

}  // namespace tt::runners::blaze::tts_scheduler
