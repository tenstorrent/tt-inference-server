// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <cstddef>

#include "domain/tts/tts_types.hpp"

namespace tt::api {

/**
 * Decides when a streamed TTS response may send its status line, and how it
 * ends. The 200 and the WAV header wait for the first chunk that carries
 * audio, so a request that ends without audio (an error, a cancel, or a
 * model that stops at once) gets an error status instead of an empty WAV.
 * Once the 200 is out the status can no longer change. Not thread-safe: the
 * writer calls it on its event loop only.
 */
class TtsResponseGate {
 public:
  enum class End {
    Ignore,        // the stream already ended
    Close,         // 200 sent and the request completed: close normally
    Drop,          // 200 sent but the request did not complete (cancelled
                   // or failed): drop the connection without the chunked
                   // terminator, so the client sees a broken transfer and
                   // not a short WAV that looks finished
    ErrorStatus,   // nothing sent yet: answer with an error status
  };

  /** True when this chunk is the first with audio: send the 200 now. */
  bool onAudio(std::size_t samples) {
    if (ended || samples == 0) {
      return false;
    }
    samplesSeen += samples;
    if (committed) {
      return false;
    }
    committed = true;
    return true;
  }

  End onFinish(tt::domain::tts::TtsFinishReason reason) {
    if (ended) {
      return End::Ignore;
    }
    ended = true;
    if (!committed) {
      return End::ErrorStatus;
    }
    return reason == tt::domain::tts::TtsFinishReason::Completed
               ? End::Close
               : End::Drop;
  }

  /** The stream ended for another reason (the client went away). */
  void markEnded() { ended = true; }

  bool isCommitted() const { return committed; }
  bool isEnded() const { return ended; }
  std::size_t samples() const { return samplesSeen; }

 private:
  bool committed = false;
  bool ended = false;
  std::size_t samplesSeen = 0;
};

}  // namespace tt::api
