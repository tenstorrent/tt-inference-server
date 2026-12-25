// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/audio_codec.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using tt::utils::audio_codec::audioChunkToPcm16Bytes;
using tt::utils::audio_codec::bf16SamplesToPcm16Bytes;

// The conversion as it was written before the pre-sized loop (one append per
// byte), kept here unchanged as the reference the new loop must match.
std::string referencePcm16Bytes(const std::vector<uint16_t>& samplesBf16) {
  auto bf16ToFloat = [](uint16_t raw) {
    const uint32_t bits = static_cast<uint32_t>(raw) << 16;
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
  };
  auto appendPcm16 = [](std::string& out, float sample) {
    const float clamped = std::clamp(sample, -1.0F, 1.0F);
    const auto pcm =
        static_cast<int16_t>(clamped * std::numeric_limits<int16_t>::max());
    const auto raw = static_cast<uint16_t>(pcm);
    out.push_back(static_cast<char>(raw & 0xFFu));
    out.push_back(static_cast<char>((raw >> 8) & 0xFFu));
  };

  std::string out;
  out.reserve(samplesBf16.size() * sizeof(int16_t));
  for (uint16_t sample : samplesBf16) {
    appendPcm16(out, bf16ToFloat(sample));
  }
  return out;
}

std::vector<uint16_t> everyBf16Value() {
  std::vector<uint16_t> all(65536);
  for (uint32_t i = 0; i < all.size(); ++i) {
    all[i] = static_cast<uint16_t>(i);
  }
  return all;
}

int16_t sampleAt(const std::string& bytes, size_t i) {
  const auto lo = static_cast<unsigned char>(bytes[2 * i]);
  const auto hi = static_cast<unsigned char>(bytes[2 * i + 1]);
  return static_cast<int16_t>(static_cast<uint16_t>(lo | (hi << 8)));
}

int16_t pcmOf(uint16_t bf16) {
  return sampleAt(bf16SamplesToPcm16Bytes({bf16}), 0);
}

}  // namespace

// All 65536 inputs: zeros, denormals, normals, values past +-1 (clipped),
// infinities and every NaN pattern.
TEST(AudioCodecPcm16, EveryBf16ValueMatchesTheReference) {
  const std::vector<uint16_t> all = everyBf16Value();
  const std::string got = bf16SamplesToPcm16Bytes(all);
  const std::string want = referencePcm16Bytes(all);
  ASSERT_EQ(got.size(), all.size() * 2);
  ASSERT_EQ(want.size(), all.size() * 2);
  size_t differ = 0;
  for (size_t i = 0; i < all.size(); ++i) {
    if (got[2 * i] != want[2 * i] || got[2 * i + 1] != want[2 * i + 1]) {
      if (++differ <= 5) {
        ADD_FAILURE() << "bf16 0x" << std::hex << i << std::dec << ": got "
                      << sampleAt(got, i) << ", reference "
                      << sampleAt(want, i);
      }
    }
  }
  EXPECT_EQ(differ, 0u);
}

TEST(AudioCodecPcm16, KnownValues) {
  EXPECT_EQ(pcmOf(0x0000), 0);       // +0
  EXPECT_EQ(pcmOf(0x8000), 0);       // -0
  EXPECT_EQ(pcmOf(0x0001), 0);       // smallest denormal
  EXPECT_EQ(pcmOf(0x807F), 0);       // negative denormal
  EXPECT_EQ(pcmOf(0x3F00), 16383);   // 0.5 truncates toward zero
  EXPECT_EQ(pcmOf(0xBF00), -16383);  // -0.5
  EXPECT_EQ(pcmOf(0x3F80), 32767);   // 1.0
  EXPECT_EQ(pcmOf(0xBF80), -32767);  // -1.0
  EXPECT_EQ(pcmOf(0x4000), 32767);   // 2.0 clips
  EXPECT_EQ(pcmOf(0xC000), -32767);  // -2.0 clips
  EXPECT_EQ(pcmOf(0x7F80), 32767);   // +inf clips
  EXPECT_EQ(pcmOf(0xFF80), -32767);  // -inf clips
  EXPECT_EQ(pcmOf(0x7FC0), 0);       // quiet NaN
  EXPECT_EQ(pcmOf(0xFFC0), 0);       // negative quiet NaN
  EXPECT_EQ(pcmOf(0x7F81), 0);       // signalling NaN
}

TEST(AudioCodecPcm16, KeepsOrderAndLittleEndianBytes) {
  // 1.0, -1.0, 0.5: 0x7FFF, 0x8001, 0x3FFF.
  const std::string bytes = bf16SamplesToPcm16Bytes({0x3F80, 0xBF80, 0x3F00});
  const std::string want("\xFF\x7F\x01\x80\xFF\x3F", 6);
  EXPECT_EQ(bytes, want);
  EXPECT_TRUE(bf16SamplesToPcm16Bytes({}).empty());
}

TEST(AudioCodecPcm16, ChunkConversionUsesTheChunkSamples) {
  tt::domain::tts::TtsAudioChunk chunk;
  chunk.samplesBf16 = everyBf16Value();
  EXPECT_EQ(audioChunkToPcm16Bytes(chunk),
            referencePcm16Bytes(chunk.samplesBf16));
}
