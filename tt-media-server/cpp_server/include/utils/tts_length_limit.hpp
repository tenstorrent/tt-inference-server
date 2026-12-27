// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>

#include "utils/tts_text_split.hpp"

// A limit on generated speech tokens that follows the text
// (TTS_MAX_NEW_TOKENS_TEXT_PERCENT, TTS_MAX_NEW_TOKENS_TEXT_BASE).
//
// A request that misses end of speech keeps generating to the fixed cap
// (TTS_MAX_NEW_TOKENS) however short its text is: a ten-word sentence can run
// for minutes. That audio is not the text. A lower fixed cap is no answer,
// because it cuts real audio: digits, lists of short sentences and Chinese or
// Japanese text need far more speech tokens per character than plain prose.
// So the limit is built from an estimate of what this text needs.
namespace tt::utils::tts_length_limit {

namespace detail {

// Speech tokens one code point is estimated to need.
//   0   whitespace and control characters
//   45  a sentence mark: its pause and the slower speech around it
//   25  a clause mark, for the same reason
//   24  a digit: it is read out as a word or more
//   3   a letter of the Latin, Greek or Cyrillic script
//   16  a kana, a CJK ideograph or a Hangul syllable: a syllable or more each
//   15  anything else: other symbols and scripts, emoji, and each byte of
//       ill-formed UTF-8 (read as U+FFFD)
// The two mark weights are set by lists of one-word sentences and by comma
// lists, where the marks carry most of the audio.
inline uint32_t weight(char32_t c) {
  if (c <= 0x20 || c == 0x7F || c == 0x85 || c == 0xA0 || c == 0x1680 ||
      (c >= 0x2000 && c <= 0x200B) || c == 0x2028 || c == 0x2029 ||
      c == 0x202F || c == 0x205F || c == 0x3000 || c == 0xFEFF) {
    return 0;
  }
  if (c == '.' || c == '!' || c == '?' || c == 0x2026 || c == 0x3002 ||
      c == 0xFF01 || c == 0xFF1F || c == 0xFF0E) {
    return 45;
  }
  if (c == ',' || c == ';' || c == ':' || c == '-' || c == '(' || c == ')' ||
      c == 0x2013 || c == 0x2014 || c == 0xFF0C || c == 0x3001 || c == 0xFF1B ||
      c == 0xFF1A) {
    return 25;
  }
  if ((c >= '0' && c <= '9') || (c >= 0xFF10 && c <= 0xFF19)) {
    return 24;
  }
  if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
      (c >= 0xC0 && c <= 0x24F && c != 0xD7 && c != 0xF7) ||
      (c >= 0x370 && c <= 0x52F)) {
    return 3;
  }
  if ((c >= 0x3040 && c <= 0x30FF) || (c >= 0x3400 && c <= 0x9FFF) ||
      (c >= 0xAC00 && c <= 0xD7AF) || (c >= 0xF900 && c <= 0xFAFF) ||
      (c >= 0x20000 && c <= 0x2FFFF)) {
    return 16;
  }
  return 15;
}

// A sum as a token count: the largest count when it is past that.
inline uint32_t toTokenCount(uint64_t sum) {
  return static_cast<uint32_t>(
      std::min<uint64_t>(sum, std::numeric_limits<uint32_t>::max()));
}

}  // namespace detail

// The speech tokens a text is estimated to need: the sum of one weight per
// code point (see detail::weight). The text is decoded the way the splitter
// decodes it, so each byte that is not part of a well-formed UTF-8 sequence
// counts as one unknown character.
inline uint32_t speechTokensFor(std::string_view utf8) {
  uint64_t sum = 0;
  size_t i = 0;
  while (i < utf8.size()) {
    size_t len = 1;
    sum += detail::weight(tts_split::detail::decodeAt(utf8, i, len));
    i += len;
  }
  return detail::toTokenCount(sum);
}

// The most speech tokens a request with this text may generate:
// base + percent % of the estimate, rounded up, at least 1 and at most
// fixedCap when that is set. 0 when percent is 0: the limit by text is off
// and the fixed cap alone applies.
inline uint32_t limitFor(uint32_t percent, uint32_t base, uint32_t fixedCap,
                         std::string_view text) {
  if (percent == 0) {
    return 0;
  }
  const uint64_t estimate = speechTokensFor(text);
  const uint64_t byText = base + (estimate * percent + 99) / 100;
  const uint64_t top =
      fixedCap > 0 ? fixedCap : std::numeric_limits<uint32_t>::max();
  return static_cast<uint32_t>(std::clamp<uint64_t>(byText, 1, top));
}

}  // namespace tt::utils::tts_length_limit
