// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "api/response_writer/streaming_wav_response_writer.hpp"

#include <algorithm>
#include <utility>
#include <variant>

#include "api/error_response.hpp"
#include "utils/audio_codec.hpp"
#include "utils/logger.hpp"

namespace tt::api {

namespace {

using tt::domain::tts::TtsAudioChunk;
using tt::domain::tts::TtsFinishReason;

const char* finishReasonLabel(TtsFinishReason reason) {
  switch (reason) {
    case TtsFinishReason::Completed:
      return "completed";
    case TtsFinishReason::Cancelled:
      return "cancelled";
    case TtsFinishReason::Error:
    case TtsFinishReason::NoAudio:  // the service passes it on as Error
      return "error";
  }
  return "unknown";
}

// A request that ends before any audio gets an error status, not a 200 with
// an empty WAV.
drogon::HttpResponsePtr noAudioResponse(TtsFinishReason reason) {
  switch (reason) {
    case TtsFinishReason::Cancelled:
      return errorResponse(drogon::k503ServiceUnavailable,
                           "TTS generation was cancelled before any audio",
                           "service_unavailable");
    case TtsFinishReason::Completed:
      return errorResponse(drogon::k500InternalServerError,
                           "TTS generation finished without audio",
                           "server_error", Json::nullValue, "empty_audio");
    case TtsFinishReason::Error:
    case TtsFinishReason::NoAudio:
      break;
  }
  return errorResponse(drogon::k500InternalServerError,
                       "TTS generation failed", "server_error");
}

}  // namespace

StreamingWavResponseWriter::StreamingWavResponseWriter(
    trantor::EventLoop* loop, StreamingWavResponseWriterParams params)
    : loop(loop), params(std::move(params)) {}

std::shared_ptr<StreamingWavResponseWriter> StreamingWavResponseWriter::create(
    trantor::EventLoop* loop, StreamingWavResponseWriterParams params) {
  return std::shared_ptr<StreamingWavResponseWriter>(
      new StreamingWavResponseWriter(loop, std::move(params)));
}

void StreamingWavResponseWriter::start(
    std::function<void(const drogon::HttpResponsePtr&)> respondFn) {
  respond = std::move(respondFn);
}

void StreamingWavResponseWriter::handleEvent(
    tt::domain::tts::TtsEvent&& event) {
  auto self = shared_from_this();
  if (auto chunk = std::get_if<TtsAudioChunk>(&event)) {
    if (done.load()) {
      return;
    }
    loop->queueInLoop(
        [self, samples = std::move(chunk->samplesBf16),
         emitUs = chunk->emitUs]() { self->onAudioInLoop(samples, emitUs); });
    return;
  }
  if (auto reason = std::get_if<TtsFinishReason>(&event)) {
    loop->queueInLoop(
        [self, reason = *reason]() { self->onFinishInLoop(reason); });
  }
}

void StreamingWavResponseWriter::onAudioInLoop(
    const std::vector<uint16_t>& samplesBf16, uint64_t emitUs) {
  if (done.load()) {
    return;
  }
  const std::size_t samples = samplesBf16.size();
  const bool first = gate.onAudio(samples);
  if (samples == 0) {
    return;
  }
  std::string bytes =
      tt::utils::audio_codec::bf16SamplesToPcm16Bytes(samplesBf16);
  if (*streamPtr) {
    if (!(*streamPtr)->send(bytes)) {
      abort();
      return;
    }
    noteHanded(emitUs, samples);
    return;
  }
  earlyBuffer->push_back(std::move(bytes));
  earlyMeta.emplace_back(emitUs, samples);
  if (first && respond) {
    respond(buildResponse());
  }
}

void StreamingWavResponseWriter::noteHanded(uint64_t emitUs,
                                            std::size_t samples) {
  const uint64_t nowUs = tt::utils::steadyNowUs();
  const uint64_t perSecond =
      static_cast<uint64_t>(params.sampleRateHz) *
      std::max<uint64_t>(params.channels, 1);
  const uint64_t audioUs =
      perSecond == 0 ? 0 : static_cast<uint64_t>(samples) * 1000000 / perSecond;
  auto& lag = tt::utils::TtsDeliveryLag::instance();
  lag.record(emitUs, nowUs, playback.onHanded(nowUs, audioUs));
  // Whichever stream first finds the interval over writes the line.
  if (auto p = lag.takeIfDue(nowUs, 10ULL * 1000 * 1000)) {
    const auto drain = tt::utils::TtsDrainMeter::instance().take(nowUs);
    TT_LOG_INFO(
        "TTS_DELIVERY chunks={} lag_p50_ms={} lag_p99_ms={} lag_max_ms={:.1f} "
        "late_chunks={} late_max_ms={:.1f} drain_cpu_pct={:.1f} "
        "drain_msgs_s={} drain_peak_msgs_s={}",
        p->chunks, p->lagP50Ms, p->lagP99Ms,
        static_cast<double>(p->lagMaxUs) / 1000.0, p->lateChunks,
        static_cast<double>(p->lateMaxUs) / 1000.0, drain.cpuPct,
        drain.msgsPerSecond, drain.peakPerSecond);
  }
}

void StreamingWavResponseWriter::onFinishInLoop(TtsFinishReason reason) {
  switch (gate.onFinish(reason)) {
    case TtsResponseGate::End::Ignore:
      return;
    case TtsResponseGate::End::ErrorStatus: {
      done.store(true);
      earlyBuffer->clear();
      earlyMeta.clear();
      TT_LOG_WARN(
          "[StreamingWavResponseWriter] TTS task {} ended with no audio "
          "({}); answering with an error status",
          params.task_id, finishReasonLabel(reason));
      if (respond) {
        respond(noAudioResponse(reason));
      }
      return;
    }
    case TtsResponseGate::End::Drop:
      // The 200 is out, so the status cannot say it. Close the socket before
      // the stream would send its terminator: a chunked body without one is
      // a failed transfer to every HTTP client. This loop is the request's
      // own I/O loop, so forceClose() takes effect before anything else is
      // written, and the stream's own close() then finds no connection.
      TT_LOG_WARN(
          "[StreamingWavResponseWriter] TTS task {} ended ({}) after {} "
          "samples were sent; dropping the connection",
          params.task_id, finishReasonLabel(reason), gate.samples());
      done.store(true);
      earlyBuffer->clear();
      earlyMeta.clear();
      if (auto conn = params.connection.lock()) {
        conn->forceClose();
        streamPtr->reset();
        return;
      }
      // No connection to cut: fall back to a normal close.
      if (*streamPtr) {
        (*streamPtr)->close();
      }
      return;
    case TtsResponseGate::End::Close:
      if (!done.exchange(true) && *streamPtr) {
        (*streamPtr)->close();
      }
      // Without a stream yet, buildResponse()'s callback closes it.
      return;
  }
}

void StreamingWavResponseWriter::abort() {
  gate.markEnded();
  if (done.exchange(true)) {
    return;
  }
  TT_LOG_INFO(
      "[StreamingWavResponseWriter] Aborting TTS stream for task {}; "
      "notifying service",
      params.task_id);
  if (params.onCancelRequest) {
    params.onCancelRequest(params.task_id);
  }
  auto self = shared_from_this();
  loop->queueInLoop([self]() {
    if (*self->streamPtr) {
      (*self->streamPtr)->close();
    }
  });
}

drogon::HttpResponsePtr StreamingWavResponseWriter::buildResponse() {
  auto self = shared_from_this();
  auto resp = drogon::HttpResponse::newAsyncStreamResponse(
      [self](drogon::ResponseStreamPtr stream) mutable {
        *self->streamPtr = std::move(stream);
        if (!(*self->streamPtr)
                 ->send(tt::utils::audio_codec::makeStreamingPcm16WavHeader(
                     self->params.sampleRateHz, self->params.channels))) {
          self->abort();
          return;
        }
        for (size_t i = 0; i < self->earlyBuffer->size(); ++i) {
          if (!(*self->streamPtr)->send((*self->earlyBuffer)[i])) {
            self->abort();
            return;
          }
          if (i < self->earlyMeta.size()) {
            self->noteHanded(self->earlyMeta[i].first,
                             self->earlyMeta[i].second);
          }
        }
        self->earlyBuffer->clear();
        self->earlyMeta.clear();
        if (self->done.load()) {
          (*self->streamPtr)->close();
        }
      });

  resp->setContentTypeString("audio/wav");
  resp->addHeader("Cache-Control", "no-cache");
  resp->addHeader("Connection", "keep-alive");
  resp->addHeader("X-Accel-Buffering", "no");
  return resp;
}

}  // namespace tt::api
