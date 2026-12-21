// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "runtime/runners/blaze_runner/blaze_tts_scheduler_factory.hpp"
#include "runtime/runners/blaze_runner/tts_slot_acks.hpp"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "config/types.hpp"
#include "utils/logger.hpp"
#include "utils/tts_tokenizer.hpp"

#if __has_include(<tt_llm_engine/scheduler/tts/tts_scheduler.hpp>) && \
    __has_include(<tt_llm_engine/pipeline/mock_pipeline.hpp>) &&        \
    __has_include(<tt_llm_engine/pipeline/encoder_pipeline.hpp>) &&     \
    __has_include(<tt_llm_engine/pipeline/decoder_pipeline.hpp>)
#define TT_MEDIA_SERVER_HAS_REAL_TTS_SCHEDULER 1
#include <tt_llm_engine/pipeline/decoder_pipeline.hpp>
#include <tt_llm_engine/pipeline/encoder_pipeline.hpp>
#include <tt_llm_engine/pipeline/mock_pipeline.hpp>
#include <tt_llm_engine/scheduler/scheduler_types.hpp>
#include <tt_llm_engine/scheduler/tts/tts_scheduler.hpp>
#endif

#if defined(TT_MEDIA_SERVER_HAS_REAL_TTS_SCHEDULER) && \
    defined(TT_MEDIA_SERVER_TTS_FULL_PIPELINES) &&     \
    __has_include(<tt_llm_engine/pipeline/decoder_socket_pipeline.hpp>) && \
    __has_include(<tt_llm_engine/pipeline/encoder_socket_pipeline.hpp>) && \
    __has_include(<tt_llm_engine/pipeline/socket_pipeline.hpp>) &&         \
    __has_include(<tt_llm_engine/pipeline/speechlm_wire_codec.hpp>)
#define TT_MEDIA_SERVER_HAS_TTS_SOCKET_PIPELINES 1
#include <tt_llm_engine/pipeline/decoder_socket_pipeline.hpp>
#include <tt_llm_engine/pipeline/encoder_socket_pipeline.hpp>
#include <tt_llm_engine/pipeline/socket_pipeline.hpp>
#include <tt_llm_engine/pipeline/speechlm_wire_codec.hpp>
#endif

#if defined(TT_MEDIA_SERVER_HAS_TTS_SOCKET_PIPELINES) && \
    __has_include(<tt_llm_engine/pipeline/multi_decoder_pipeline.hpp>)
#define TT_MEDIA_SERVER_HAS_TTS_MULTI_DECODER 1
#include <tt_llm_engine/pipeline/multi_decoder_pipeline.hpp>
#endif

// TCP encoder/decoder pipelines (tt-llm-engine 7a8c5199 and later). These live
// in the engine's core library — pure POSIX sockets, no tt-metal — so they are
// guarded separately from the shm socket pipelines above and are absent on
// older engine pins.
#if __has_include(<tt_llm_engine/pipeline/encoder_tcp_pipeline.hpp>) && \
    __has_include(<tt_llm_engine/pipeline/decoder_tcp_pipeline.hpp>)
#define TT_MEDIA_SERVER_HAS_TTS_TCP_PIPELINES 1
#include <tt_llm_engine/pipeline/decoder_tcp_pipeline.hpp>
#include <tt_llm_engine/pipeline/encoder_tcp_pipeline.hpp>
#endif

namespace tt::runners::blaze {

namespace {

uint16_t floatToBf16(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  return static_cast<uint16_t>(bits >> 16);
}

class MockTtsScheduler final : public tts_scheduler::ITtsScheduler {
 public:
  MockTtsScheduler(uint32_t audioSampleRateHz, uint16_t audioChannels,
                   size_t maxUsers)
      : audioSampleRateHz(audioSampleRateHz),
        audioChannels(audioChannels),
        slotBusy(std::max<size_t>(maxUsers, 1), false) {}

  void start() override {}
  void stop() override {}

  bool pushRequest(const tts_scheduler::SchedulerRequest& request) override {
    tts_scheduler::SchedulerResponse response;
    response.type = request.type;
    response.requestId = request.requestId;
    response.taskId = request.taskId;
    response.slotId = request.slotId;

    switch (request.type) {
      case tts_scheduler::RequestType::ALLOCATE:
        response.slotId = allocateSlot();
        if (response.slotId == tts_scheduler::INVALID_SLOT) {
          response.errorCode = -1;
          response.error = "Mock TTS scheduler has no free slots";
        }
        break;
      case tts_scheduler::RequestType::STOP:
      case tts_scheduler::RequestType::EVICT:
        releaseSlot(request.slotId);
        break;
      case tts_scheduler::RequestType::CONTINUE:
      case tts_scheduler::RequestType::SUBMIT:
        break;
    }

    responses.push_back(std::move(response));
    return true;
  }

  bool submit(const tts_scheduler::TtsSubmit& request) override {
    tts_scheduler::SchedulerResponse response;
    response.type = tts_scheduler::RequestType::SUBMIT;
    response.requestId = request.requestId;
    response.taskId = request.taskId;
    response.slotId = request.slotId;
    if (!isValidSlot(request.slotId) || !slotBusy[request.slotId]) {
      response.errorCode = -1;
      response.error = "Mock TTS scheduler received SUBMIT for an invalid slot";
      responses.push_back(std::move(response));
      return true;
    }

    responses.push_back(std::move(response));
    enqueueAudio(request);
    return true;
  }

  bool tryPopResponse(tts_scheduler::SchedulerResponse& response) override {
    if (responses.empty()) {
      return false;
    }
    response = std::move(responses.front());
    responses.erase(responses.begin());
    return true;
  }

  bool tryPopToken(tts_scheduler::TokenOutput& output) override {
    if (tokens.empty()) {
      return false;
    }
    output = std::move(tokens.front());
    tokens.erase(tokens.begin());
    return true;
  }

  bool tryPopAudio(tts_scheduler::AudioOutput& output) override {
    if (audio.empty()) {
      return false;
    }
    output = std::move(audio.front());
    audio.erase(audio.begin());
    return true;
  }

  bool enqueueVoiceEncode(tts_scheduler::VoiceEncodeRequest request) override {
    tts_scheduler::VoiceEncodeResult result;
    result.requestId = request.requestId;
    result.status = tts_scheduler::VoiceEncodeStatus::Completed;
    result.speechIds = {12, 34, 56};
    voiceResults.push_back(std::move(result));
    return true;
  }

  bool tryPopVoiceEncodeResult(
      tts_scheduler::VoiceEncodeResult& result) override {
    if (voiceResults.empty()) {
      return false;
    }
    result = std::move(voiceResults.front());
    voiceResults.erase(voiceResults.begin());
    return true;
  }

 private:
  bool isValidSlot(uint32_t slotId) const { return slotId < slotBusy.size(); }

  uint32_t allocateSlot() {
    for (size_t slotId = 0; slotId < slotBusy.size(); ++slotId) {
      if (!slotBusy[slotId]) {
        slotBusy[slotId] = true;
        return static_cast<uint32_t>(slotId);
      }
    }
    return tts_scheduler::INVALID_SLOT;
  }

  void releaseSlot(uint32_t slotId) {
    if (!isValidSlot(slotId)) {
      return;
    }
    slotBusy[slotId] = false;
  }

  void enqueueAudio(const tts_scheduler::TtsSubmit& request) {
    constexpr size_t kSamplesPerChunk = 960;  // 20 ms at 48 kHz.
    constexpr size_t kChunkCount = 3;

    tts_scheduler::TokenOutput terminalToken;
    terminalToken.requestId = request.requestId;
    terminalToken.taskId = request.taskId;
    terminalToken.slotId = request.slotId;
    terminalToken.final = true;
    tokens.push_back(std::move(terminalToken));

    for (size_t chunkIndex = 0; chunkIndex < kChunkCount; ++chunkIndex) {
      tts_scheduler::AudioOutput output;
      output.requestId = request.requestId;
      output.taskId = request.taskId;
      output.slotId = request.slotId;
      output.chunkIndex = static_cast<uint32_t>(chunkIndex);
      output.sampleRateHz = audioSampleRateHz;
      output.channels = audioChannels;
      output.last = chunkIndex == kChunkCount - 1;
      output.finishReason = tt::domain::tts::TtsFinishReason::Completed;
      output.samplesBf16.reserve(kSamplesPerChunk);
      for (size_t sampleIndex = 0; sampleIndex < kSamplesPerChunk;
           ++sampleIndex) {
        const bool high = ((sampleIndex / 80) + chunkIndex) % 2 == 0;
        output.samplesBf16.push_back(floatToBf16(high ? 0.10f : -0.10f));
      }
      audio.push_back(std::move(output));
    }
  }

  uint32_t audioSampleRateHz = 0;
  uint16_t audioChannels = 0;
  std::vector<bool> slotBusy;
  std::vector<tts_scheduler::SchedulerResponse> responses;
  std::vector<tts_scheduler::TokenOutput> tokens;
  std::vector<tts_scheduler::AudioOutput> audio;
  std::vector<tts_scheduler::VoiceEncodeResult> voiceResults;
};

#if defined(TT_MEDIA_SERVER_HAS_REAL_TTS_SCHEDULER)
namespace engine_tts = tt_llm_engine::scheduler::tts;
namespace engine_sched = tt_llm_engine::scheduler;
namespace engine_pipeline = tt_llm_engine::pipeline;

tts_scheduler::RequestType fromEngineRequestType(
    engine_sched::RequestType type) {
  switch (type) {
    case engine_sched::RequestType::ALLOCATE:
      return tts_scheduler::RequestType::ALLOCATE;
    case engine_sched::RequestType::SUBMIT:
      return tts_scheduler::RequestType::SUBMIT;
    case engine_sched::RequestType::CONTINUE:
      return tts_scheduler::RequestType::CONTINUE;
    case engine_sched::RequestType::STOP:
      return tts_scheduler::RequestType::STOP;
    case engine_sched::RequestType::EVICT:
      return tts_scheduler::RequestType::EVICT;
  }
  return tts_scheduler::RequestType::ALLOCATE;
}

engine_sched::RequestType toEngineRequestType(tts_scheduler::RequestType type) {
  switch (type) {
    case tts_scheduler::RequestType::ALLOCATE:
      return engine_sched::RequestType::ALLOCATE;
    case tts_scheduler::RequestType::SUBMIT:
      return engine_sched::RequestType::SUBMIT;
    case tts_scheduler::RequestType::CONTINUE:
      return engine_sched::RequestType::CONTINUE;
    case tts_scheduler::RequestType::STOP:
      return engine_sched::RequestType::STOP;
    case tts_scheduler::RequestType::EVICT:
      return engine_sched::RequestType::EVICT;
  }
  return engine_sched::RequestType::ALLOCATE;
}

engine_sched::GenerationParams toEngineGeneration(
    const tts_scheduler::GenerationParams& generation) {
  engine_sched::GenerationParams out;
  out.max_new_tokens = generation.maxNewTokens;
  out.ignore_eos = generation.ignoreEos;
  out.stop_tokens = generation.stopTokens;
  // Speech sampling. TTS has no per-request sampling knobs, so without this
  // the engine's default-constructed SamplingParams reaches blaze: temperature
  // 1.0 with top_k = -1 and top_p = 1.0, i.e. untruncated multinomial sampling
  // over the 65536-entry FSQ codebook. Every step then carries a long tail of
  // low-probability codes, which degrades the audio and keeps the model from
  // converging on <|speech_end|> -- generation runs to max_new_tokens with a
  // noise tail instead of ending naturally.
  //
  // Values come from TtsConfig (TTS_TEMPERATURE / TTS_TOP_P / TTS_TOP_K,
  // defaulting to 1.0 / 0.9 / 64, plus TTS_REPETITION_PENALTY /
  // TTS_FREQUENCY_PENALTY, defaulting to 1.1 / 0.1). A zero
  // means "not set" and leaves the engine's own default in place, which only
  // happens for callers that build GenerationParams directly, such as tests.
  if (generation.temperature > 0.0F) {
    out.sampling.temperature = generation.temperature;
  }
  if (generation.topP > 0.0F) {
    out.sampling.top_p = generation.topP;
  }
  if (generation.topK > 0) {
    out.sampling.top_k = static_cast<int32_t>(generation.topK);
  }
  // The engine copies these onto every wire row (speechlm_writer); blaze
  // applies them on device from 1721755859.
  out.sampling.repetition_penalty = generation.repetitionPenalty;
  out.sampling.frequency_penalty = generation.frequencyPenalty;
  return out;
}

tts_scheduler::VoiceEncodeStatus fromEngineVoiceStatus(
    engine_tts::VoiceEncodeStatus status) {
  switch (status) {
    case engine_tts::VoiceEncodeStatus::COMPLETED:
      return tts_scheduler::VoiceEncodeStatus::Completed;
    case engine_tts::VoiceEncodeStatus::CANCELLED:
      return tts_scheduler::VoiceEncodeStatus::Cancelled;
    case engine_tts::VoiceEncodeStatus::ERROR:
      return tts_scheduler::VoiceEncodeStatus::Error;
  }
  return tts_scheduler::VoiceEncodeStatus::Error;
}

template <typename AudioOut>
bool isLastAudioOutput(const AudioOut& audio) {
  if constexpr (requires { audio.last; }) {
    return audio.last;
  }
  return false;
}

engine_tts::TtsSchedulerParams makeEngineTtsParams(
    const tt::config::TtsConfig& config) {
  constexpr uint32_t CODEBOOK_SIZE = 65536;
  const auto& tokenizer =
      tt::utils::tts_tokenizer::tokenizerForPath(config.tokenizerPath);

  engine_tts::TtsSchedulerParams params;
  params.max_users = static_cast<uint32_t>(config.maxUsers);
  // Chunk ramp, three tiers. The engine renamed chunk_tokens -> tc_chunk_tokens
  // and added sc_chunk_tokens when it took the v2 customer requirements
  // (nanicic-TTS-llm-engine f1cda64), so these names are not interchangeable
  // with the pre-f1cda64 field set.
  //
  //   17 tok -> 0.22 s returned -> next chunk due in 180 ms
  //   32 tok -> 0.40 s returned -> next chunk due in 400 ms
  //   48 tok -> 0.72 s returned -> next chunk due in 720 ms
  params.first_chunk_tokens = config.firstChunkTokens;
  params.sc_chunk_tokens = config.secondChunkTokens;
  params.tc_chunk_tokens = config.chunkTokens;

  // Deadlines and FC targets, ms here -> us in the engine. The server's
  // defaults are derived from the chunk sizes above, and the engine's own
  // defaults are the same 180/400/720 + 100/125, so the two agree unless
  // someone overrides one side.
  params.sc_deadline_us = static_cast<uint64_t>(config.scP99Ms) * 1000;
  params.tc_deadline_us = static_cast<uint64_t>(config.tcP99Ms) * 1000;
  params.fourth_plus_deadline_us = static_cast<uint64_t>(config.tc4P99Ms) * 1000;
  // fc_p50_target_us / fc_p99_target_us were removed from the engine in
  // b4e10f8 ("Removing some unused env vars") -- measurement targets the
  // scheduler never acted on. TTS_FC_P50_MS / TTS_FC_P99_MS are still parsed
  // into config for the benchmark harness; they just aren't sent any more.

  params.max_batch_size = static_cast<uint32_t>(config.maxBatchSize);
  // Rows per fused H2D page (m), a separate lever from max_batch_size (B). B
  // caps how many chunks are mid-flight; m caps how many distinct users ride
  // one device step. Saturating a P-stage device pipeline needs roughly P
  // pages in flight, i.e. B >= P * m, so B has to be free to exceed m — which
  // is why TTS_PAGE_WIDTH exists and B is no longer clamped to the wire.
  //
  // TTS_PAGE_WIDTH=0 (the default) keeps the old coupling: m follows B, up to
  // the default 8-row wire. Either way m is clamped, so an oversized B cannot
  // corrupt page assembly; a width above the wire's rows (TTS_WIRE_ROWS, read
  // by the engine) is refused by TtsScheduler at start-up. m must still match
  // the m the launched device pipeline was
  // compiled for: the socket descriptor carries no width field, so a mismatch
  // is a silent misread of every page rather than an error.
  static_assert(tt::config::defaults::TTS_PAGE_WIDTH_MAX ==
                    engine_pipeline::MAX_PAGE_ROWS,
                "TTS_PAGE_WIDTH_MAX must track pipeline::MAX_PAGE_ROWS");
  const size_t resolvedPageWidth =
      config.pageWidth != 0
          ? std::min(config.pageWidth, tt::config::defaults::TTS_PAGE_WIDTH_MAX)
          : std::min(config.maxBatchSize,
                     tt::config::defaults::TTS_PAGE_WIDTH_FOLLOW_MAX);
  params.page_width = static_cast<uint32_t>(resolvedPageWidth);
  params.speech_end_token = tt::utils::tts_tokenizer::tokenIdFor(
      tokenizer, tt::utils::tts_tokenizer::SPEECH_END_TOKEN);
  params.speech_token_base = tt::utils::tts_tokenizer::tokenIdFor(
      tokenizer, tt::utils::tts_tokenizer::SPEECH_TOKEN_BASE);
  params.speech_vocab_size = CODEBOOK_SIZE;
  if (config.maxNewTokens != 0) {
    params.max_new_tokens = config.maxNewTokens;
  }

  // Log the resolved ids. The engine stops generation only on
  // speech_end_token, so a wrong id here is indistinguishable at runtime from
  // "the model never emits EOS": generation just runs to max_new_tokens, or
  // stops at random points if the id collides with a token the model does
  // emit. Printing it turns that into a one-line check against the tokenizer
  // (python: tokenizer.convert_tokens_to_ids("<|speech_end|>")).
  //
  // Note the id is read from the full vocab (Tokenizer::getEncodedVocab
  // indexes by id over GetVocabSize()), NOT from the tokenizer's
  // special-token set — an added token with "special": false resolves here
  // exactly the same as a special-flagged one. specialTokenIds_ is used only
  // to strip tokens from decoded text.
  TT_LOG_INFO(
      "makeTtsScheduler: tokenizer ids — speech_end={} speech_token_base={} "
      "vocab_size={} max_new_tokens={} max_batch_size={} page_width={} "
      "temperature={} top_p={} top_k={} repetition_penalty={} "
      "frequency_penalty={}",
      params.speech_end_token, params.speech_token_base,
      tokenizer.getEncodedVocab().size(), params.max_new_tokens,
      params.max_batch_size, params.page_width, config.temperature, config.topP,
      config.topK, config.repetitionPenalty, config.frequencyPenalty);
  return params;
}

class RealTtsScheduler final : public tts_scheduler::ITtsScheduler {
 public:
  RealTtsScheduler(std::unique_ptr<engine_tts::TtsScheduler> scheduler,
                   uint32_t audioSampleRateHz, uint16_t audioChannels)
      : impl(std::move(scheduler)),
        audioSampleRateHz(audioSampleRateHz),
        audioChannels(audioChannels) {}

  void start() override { impl->start(); }
  void stop() override { impl->stop(); }

  bool pushRequest(const tts_scheduler::SchedulerRequest& request) override {
    rememberRequest(request.requestId, request.taskId);
    engine_sched::ISRequest engineRequest;
    engineRequest.type = toEngineRequestType(request.type);
    engineRequest.request_id = static_cast<uint32_t>(request.requestId);
    engineRequest.slot_id = request.slotId;
    if (request.type == tts_scheduler::RequestType::ALLOCATE) {
      engineRequest.tokens = request.prefixTokens;
    }
    return impl->push_request(engineRequest);
  }

  bool submit(const tts_scheduler::TtsSubmit& request) override {
    rememberRequest(request.requestId, request.taskId);
    rememberSlot(request.slotId, request.requestId, request.taskId);
    engine_tts::TtsSubmit submitRequest;
    submitRequest.request_id = static_cast<uint32_t>(request.requestId);
    submitRequest.slot_id = request.slotId;
    submitRequest.prompt_tokens = request.promptTokens;
    submitRequest.gen = toEngineGeneration(request.generation);
    return impl->submit(submitRequest);
  }

  bool tryPopResponse(tts_scheduler::SchedulerResponse& response) override {
    engine_sched::SchedulerResponse engineResponse;
    if (!impl->try_pop_response(engineResponse)) {
      return false;
    }

    response.type = fromEngineRequestType(engineResponse.request_type);
    response.requestId = engineResponse.request_id;
    response.taskId = taskForRequest(engineResponse.request_id);
    response.slotId = engineResponse.slot_id;
    response.errorCode = engineResponse.error_code;
    if (engineResponse.error_code != engine_sched::request_error::kOk) {
      response.error = "TTS scheduler request failed with error_code=" +
                       std::to_string(engineResponse.error_code);
    }

    if (response.type == tts_scheduler::RequestType::ALLOCATE &&
        response.errorCode == engine_sched::request_error::kOk &&
        response.slotId != tts_scheduler::INVALID_SLOT) {
      rememberSlot(response.slotId, response.requestId, response.taskId);
    } else if (response.type == tts_scheduler::RequestType::EVICT) {
      // A late EVICT ack must not drop the mapping of the next request on
      // the slot (see tts_slot_acks.hpp).
      auto it = slotContexts.find(response.slotId);
      if (it != slotContexts.end() &&
          evictAckClearsRequest(it->second.requestId, response.requestId)) {
        slotContexts.erase(it);
      }
    }

    return true;
  }

  bool tryPopToken(tts_scheduler::TokenOutput& output) override {
    engine_sched::OutputMessage engineOutput;
    if (!impl->try_pop_output(engineOutput)) {
      return false;
    }

    output.slotId = engineOutput.slot_id;
    output.requestId = requestForSlot(engineOutput.slot_id);
    output.taskId = taskForSlot(engineOutput.slot_id);
    output.tokenId = engineOutput.token_id;
    output.final = engineOutput.is_complete;
    return true;
  }

  bool tryPopAudio(tts_scheduler::AudioOutput& output) override {
    engine_tts::AudioOut audio;
    if (!impl->try_pop_audio(audio)) {
      return false;
    }

    output.slotId = audio.uid;
    output.requestId = requestForSlot(audio.uid);
    output.taskId = taskForSlot(audio.uid);
    output.chunkIndex = audio.chunk_index;
    output.samplesBf16 = std::move(audio.samples_bf16);
    output.sampleRateHz = audioSampleRateHz;
    output.channels = audioChannels;
    output.emitUs = audio.emit_us;
    output.last = isLastAudioOutput(audio);
    return true;
  }

  bool enqueueVoiceEncode(tts_scheduler::VoiceEncodeRequest request) override {
    engine_tts::VoiceEncodeRequest engineRequest;
    engineRequest.requestId = static_cast<uint64_t>(request.requestId);
    engineRequest.wavPcm = std::move(request.wavPcm);
    // LOCAL UNBLOCK — do not commit. The tt-llm-engine fork this image builds
    // against renamed the voice-encode methods to snake_case (matching the
    // rest of TtsScheduler); restore the camelCase spelling once cpp_server
    // and the engine agree again.
    return impl->enqueue_voice_encode(std::move(engineRequest));
  }

  bool tryPopVoiceEncodeResult(
      tts_scheduler::VoiceEncodeResult& result) override {
    engine_tts::VoiceEncodeResult engineResult;
    // LOCAL UNBLOCK — see enqueue_voice_encode above.
    if (!impl->try_pop_voice_encode_result(engineResult)) {
      return false;
    }
    result.requestId = static_cast<uint32_t>(engineResult.requestId);
    result.speechIds = std::move(engineResult.speechIds);
    result.status = fromEngineVoiceStatus(engineResult.status);
    return true;
  }

 private:
  struct SlotContext {
    uint32_t requestId = 0;
    uint32_t taskId = 0;
  };

  void rememberRequest(uint32_t requestId, uint32_t taskId) {
    if (requestId != 0 && taskId != 0) {
      requestToTask[requestId] = taskId;
    }
  }

  void rememberSlot(uint32_t slotId, uint32_t requestId, uint32_t taskId) {
    if (slotId != tts_scheduler::INVALID_SLOT) {
      slotContexts[slotId] = SlotContext{requestId, taskId};
    }
  }

  uint32_t taskForRequest(uint32_t requestId) const {
    auto it = requestToTask.find(requestId);
    return it == requestToTask.end() ? requestId : it->second;
  }

  uint32_t requestForSlot(uint32_t slotId) const {
    auto it = slotContexts.find(slotId);
    return it == slotContexts.end() ? 0 : it->second.requestId;
  }

  uint32_t taskForSlot(uint32_t slotId) const {
    auto it = slotContexts.find(slotId);
    return it == slotContexts.end() ? 0 : it->second.taskId;
  }

  std::unique_ptr<engine_tts::TtsScheduler> impl;
  uint32_t audioSampleRateHz = 0;
  uint16_t audioChannels = 0;
  std::unordered_map<uint32_t, uint32_t> requestToTask;
  std::unordered_map<uint32_t, SlotContext> slotContexts;
};

#if defined(TT_MEDIA_SERVER_HAS_TTS_SOCKET_PIPELINES)
// Stand-in used when TTS_ENCODER_ENABLED=0. TtsScheduler always owns an
// encoder (it dereferences it to build EncoderDriver and again on teardown),
// so "disabled" cannot be expressed as a null pointer. This implementation
// holds no socket and never reads /dev/shm, which is the whole point: the
// server can come up against a speechlm+decoder-only deployment with no
// encoder descriptor published.
//
// inject() throws rather than silently returning fake codes. EncoderDriver
// catches it, answers that request with VoiceEncodeStatus::ERROR, and poisons
// itself so every later voice request is failed without touching the encoder.
// That is the intended outcome: a request needing reference-voice encoding
// cannot be served here, and failing loudly beats emitting audio built from
// invented FSQ codes.
class DisabledEncoderPipeline final
    : public engine_pipeline::EncoderPipelineInterface {
 public:
  void inject(const engine_pipeline::EncoderInject&) override {
    throw std::runtime_error(
        "TTS voice encoder is disabled (TTS_ENCODER_ENABLED=0); requests "
        "carrying a reference voice sample cannot be served");
  }

  // Unreachable in practice — EncoderDriver only calls this after inject()
  // returns. The sentinel is what the driver reads as "no result".
  engine_pipeline::EncoderResult read_result() override {
    return engine_pipeline::EncoderResult{.slot_id =
                                              engine_pipeline::INVALID_SLOT};
  }

  void request_stop() override {}
  void shutdown() override {}
};

std::unique_ptr<tts_scheduler::ITtsScheduler> makeRealTtsScheduler(
    const tt::config::TtsConfig& config) {
  TT_LOG_INFO("makeTtsScheduler: constructing real TtsScheduler");
  if (!config.decoderSocketPairs.empty() && config.decoderTransport != "socket") {
    throw std::runtime_error(
        "TTS_DECODER_SOCKET_PAIRS requires TTS_DECODER_TRANSPORT=socket");
  }
#if !defined(TT_MEDIA_SERVER_HAS_TTS_MULTI_DECODER)
  if (config.decoderSocketPairs.size() > 1) {
    throw std::runtime_error(
        "Multiple TTS decoders require a tt-llm-engine built with "
        "multi_decoder_pipeline.hpp; rebuild against the updated engine");
  }
#endif
  // The SpeechLM pipeline is built by TtsScheduler from this config rather
  // than injected: the scheduler derives the wire codec's page width from
  // TtsSchedulerParams::page_width, so a scheduler/codec width mismatch is
  // unrepresentable. Injecting a pre-built SocketPipeline (the pre-65cf43a7
  // contract) would reintroduce exactly that mismatch.
  const engine_pipeline::SpeechlmPipelineConfig speechlmConfig =
      engine_pipeline::SpeechlmSocketConfig{
          .h2d_socket_id = config.speechlmSocketDescriptorPrefix,
          .d2h_socket_id = config.speechlmSocketDescriptorPrefix,
          .connect_timeout_ms = config.connectTimeoutMs,
      };

  std::unique_ptr<engine_pipeline::EncoderPipelineInterface> encoder;
  if (!config.encoderEnabled) {
    TT_LOG_WARN(
        "makeTtsScheduler: TTS_ENCODER_ENABLED=0 — skipping encoder connect; "
        "voice-sample requests will be rejected");
    encoder = std::make_unique<DisabledEncoderPipeline>();
  } else if (config.encoderTransport == "tcp") {
#if defined(TT_MEDIA_SERVER_HAS_TTS_TCP_PIPELINES)
    TT_LOG_INFO("makeTtsScheduler: encoder over TCP proxy at {}:{}",
                config.encoderProxyHost, config.encoderProxyPort);
    encoder = std::make_unique<engine_pipeline::EncoderTcpPipeline>(
        config.encoderProxyHost, config.encoderProxyPort,
        config.connectTimeoutMs);
#else
    throw std::runtime_error(
        "TTS_ENCODER_TRANSPORT=tcp requires a tt-llm-engine with "
        "encoder_tcp_pipeline.hpp (commit 7a8c5199 or later)");
#endif
  } else {
    encoder = std::make_unique<engine_pipeline::EncoderSocketPipeline>(
        config.encoderSocketDescriptorPrefix,
        config.encoderSocketDescriptorPrefix, config.connectTimeoutMs);
  }

  std::unique_ptr<engine_pipeline::DecoderPipelineInterface> decoder;
  if (config.decoderTransport == "tcp") {
#if defined(TT_MEDIA_SERVER_HAS_TTS_TCP_PIPELINES)
    TT_LOG_INFO("makeTtsScheduler: decoder over TCP proxy at {}:{}",
                config.decoderProxyHost, config.decoderProxyPort);
    decoder = std::make_unique<engine_pipeline::DecoderTcpPipeline>(
        config.decoderProxyHost, config.decoderProxyPort,
        config.connectTimeoutMs);
#else
    throw std::runtime_error(
        "TTS_DECODER_TRANSPORT=tcp requires a tt-llm-engine with "
        "decoder_tcp_pipeline.hpp (commit 7a8c5199 or later)");
#endif
  } else {
    auto pairs = config.decoderSocketPairs;
    if (pairs.empty()) {
      pairs.push_back({config.decoderSocketDescriptorPrefix,
                       config.decoderSocketDescriptorPrefix});
    }
    std::vector<std::unique_ptr<engine_pipeline::DecoderPipelineInterface>> decoders;
    decoders.reserve(pairs.size());
    for (const auto& pair : pairs) {
      TT_LOG_INFO("makeTtsScheduler: decoder {} over shared memory, H2D='{}', D2H='{}'",
                  decoders.size(), pair.h2dSocketId, pair.d2hSocketId);
      decoders.push_back(std::make_unique<engine_pipeline::DecoderSocketPipeline>(
          pair.h2dSocketId, pair.d2hSocketId, config.connectTimeoutMs));
    }
#if defined(TT_MEDIA_SERVER_HAS_TTS_MULTI_DECODER)
    decoder = std::make_unique<engine_pipeline::MultiDecoderPipeline>(
        std::move(decoders));
#else
    decoder = std::move(decoders.front());
#endif
  }

  auto scheduler = std::make_unique<engine_tts::TtsScheduler>(
      speechlmConfig, std::move(encoder), std::move(decoder),
      makeEngineTtsParams(config));
  return std::make_unique<RealTtsScheduler>(
      std::move(scheduler), config.audioSampleRateHz, config.audioChannels);
}
#endif

#endif

}  // namespace

std::unique_ptr<tts_scheduler::ITtsScheduler> makeTtsScheduler(
    const tt::config::TtsConfig& config) {
  (void)config;
#if defined(TT_MEDIA_SERVER_HAS_TTS_SOCKET_PIPELINES)
  return makeRealTtsScheduler(config);
#elif defined(TT_MEDIA_SERVER_HAS_REAL_TTS_SCHEDULER)
  TT_LOG_WARN(
      "makeTtsScheduler: TtsScheduler headers are available, but "
      "socket-capable TtLlmEngine::Full is not linked");
  throw std::runtime_error(
      "TTS scheduler is not linked with socket-capable TtLlmEngine::Full");
#else
  TT_LOG_WARN(
      "makeTtsScheduler: tt-llm-engine TtsScheduler headers are not available; "
      "cannot create real TT_TTS scheduler");
  throw std::runtime_error(
      "tt-llm-engine TtsScheduler headers are not available; cannot create "
      "real TT_TTS scheduler");
#endif
}

std::unique_ptr<tts_scheduler::ITtsScheduler> makeMockTtsScheduler(
    const tt::config::TtsConfig& config) {
  TT_LOG_INFO("makeMockTtsScheduler: constructing mock TTS scheduler");
  return std::make_unique<MockTtsScheduler>(
      config.audioSampleRateHz, config.audioChannels, config.maxUsers);
}

}  // namespace tt::runners::blaze
