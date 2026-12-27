// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/tts_length_limit.hpp"

#include <gtest/gtest.h>

#include <cstdint>
#include <initializer_list>
#include <limits>
#include <string>

namespace tt::utils::tts_length_limit {
namespace {

constexpr uint32_t kMost = std::numeric_limits<uint32_t>::max();

using Points = std::initializer_list<char32_t>;

// The UTF-8 form of one code point.
std::string utf8(char32_t c) {
  std::string out;
  if (c < 0x80) {
    out += static_cast<char>(c);
  } else if (c < 0x800) {
    out += static_cast<char>(0xC0 | (c >> 6));
    out += static_cast<char>(0x80 | (c & 0x3F));
  } else if (c < 0x10000) {
    out += static_cast<char>(0xE0 | (c >> 12));
    out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (c & 0x3F));
  } else {
    out += static_cast<char>(0xF0 | (c >> 18));
    out += static_cast<char>(0x80 | ((c >> 12) & 0x3F));
    out += static_cast<char>(0x80 | ((c >> 6) & 0x3F));
    out += static_cast<char>(0x80 | (c & 0x3F));
  }
  return out;
}

uint32_t one(char32_t c) { return speechTokensFor(utf8(c)); }

TEST(TtsLengthLimit, ALetterOfLatinGreekOrCyrillicCountsThree) {
  EXPECT_EQ(speechTokensFor("a"), 3U);
  EXPECT_EQ(speechTokensFor("Z"), 3U);
  EXPECT_EQ(speechTokensFor("abc"), 9U);
  for (const char32_t c :
       Points{0xC0, 0xE9, 0x24F, 0x370, 0x3B1, 0x416, 0x52F}) {
    EXPECT_EQ(one(c), 3U) << std::hex << static_cast<uint32_t>(c);
  }
  // The two signs inside the Latin range, and the neighbours of the ranges.
  for (const char32_t c : Points{0xD7, 0xF7, 0xBF, 0x250, 0x36F, 0x530}) {
    EXPECT_EQ(one(c), 15U) << std::hex << static_cast<uint32_t>(c);
  }
}

TEST(TtsLengthLimit, ADigitCountsTwentyFour) {
  EXPECT_EQ(speechTokensFor("0"), 24U);
  EXPECT_EQ(speechTokensFor("9"), 24U);
  EXPECT_EQ(speechTokensFor("128"), 72U);
  EXPECT_EQ(one(0xFF10), 24U);
  EXPECT_EQ(one(0xFF19), 24U);
  EXPECT_EQ(one(0xFF1A), 25U);  // the wide colon after the wide digits
}

TEST(TtsLengthLimit, AKanaAnIdeographOrAHangulSyllableCountsSixteen) {
  for (const char32_t c :
       Points{0x3040, 0x3042, 0x30A2, 0x30FF, 0x3400, 0x4E2D, 0x9FFF, 0xAC00,
              0xD55C, 0xD7AF, 0xF900, 0xFAFF}) {
    EXPECT_EQ(one(c), 16U) << std::hex << static_cast<uint32_t>(c);
  }
  for (const char32_t c :
       Points{0x303F, 0x3100, 0x33FF, 0xA000, 0xABFF, 0xD7B0}) {
    EXPECT_EQ(one(c), 15U) << std::hex << static_cast<uint32_t>(c);
  }
}

TEST(TtsLengthLimit, ASentenceMarkCountsFortyFive) {
  for (const char32_t c :
       Points{U'.', U'!', U'?', 0x2026, 0x3002, 0xFF01, 0xFF1F, 0xFF0E}) {
    EXPECT_EQ(one(c), 45U) << std::hex << static_cast<uint32_t>(c);
  }
}

TEST(TtsLengthLimit, AClauseMarkCountsTwentyFive) {
  for (const char32_t c : Points{U',', U';', U':', U'-', U'(', U')', 0x2013,
                                 0x2014, 0xFF0C, 0x3001, 0xFF1B, 0xFF1A}) {
    EXPECT_EQ(one(c), 25U) << std::hex << static_cast<uint32_t>(c);
  }
}

TEST(TtsLengthLimit, WhitespaceAndControlCharactersCountNothing) {
  for (char32_t c = 0; c <= 0x20; ++c) {
    EXPECT_EQ(one(c), 0U) << static_cast<uint32_t>(c);
  }
  for (const char32_t c :
       Points{0x7F, 0x85, 0xA0, 0x1680, 0x2000, 0x200A, 0x200B, 0x2028, 0x2029,
              0x202F, 0x205F, 0x3000, 0xFEFF}) {
    EXPECT_EQ(one(c), 0U) << std::hex << static_cast<uint32_t>(c);
  }
  EXPECT_EQ(speechTokensFor(""), 0U);
  EXPECT_EQ(speechTokensFor(" \t\r\n  "), 0U);
  EXPECT_EQ(speechTokensFor(std::string(3, '\0')), 0U);
  EXPECT_EQ(one(0x200C), 15U);  // just past the last of the spaces
}

TEST(TtsLengthLimit, AnythingElseCountsFifteen) {
  for (const char32_t c : Points{U'@', U'\'', U'"', U'_', U'%', U'[', U'~',
                                 0x5D0, 0x627, 0x915, 0xE01, 0x20AC, 0xFFFD}) {
    EXPECT_EQ(one(c), 15U) << std::hex << static_cast<uint32_t>(c);
  }
}

// A code point of four bytes is one character, not four.
TEST(TtsLengthLimit, ACodePointOfFourBytesCountsOnce) {
  EXPECT_EQ(utf8(0x1F600).size(), 4U);
  EXPECT_EQ(one(0x1F600), 15U);  // an emoji
  EXPECT_EQ(one(0x20000), 16U);  // an ideograph past the first plane
  EXPECT_EQ(one(0x2FFFF), 16U);
  EXPECT_EQ(one(0x30000), 15U);
  EXPECT_EQ(one(0x10FFFF), 15U);
}

TEST(TtsLengthLimit, AMixedSentenceIsTheSumOfItsCharacters) {
  // 10 letters, a comma, an exclamation mark, two digits, two spaces.
  EXPECT_EQ(speechTokensFor("Hello, world! 42"), 30U + 25U + 45U + 48U);
  EXPECT_EQ(speechTokensFor("Hello, world. 12"), 148U);
  // Two ideographs, a wide full stop mark, three letters, a wide digit.
  EXPECT_EQ(speechTokensFor(utf8(0x4F60) + utf8(0x597D) + utf8(0x3002) + "abc" +
                            utf8(0xFF13)),
            32U + 45U + 9U + 24U);
}

// Each byte that is not part of a well-formed sequence is one unknown
// character, and the bytes around it count as they would without it.
TEST(TtsLengthLimit, EachByteOfIllFormedUtf8CountsFifteen) {
  EXPECT_EQ(speechTokensFor("\xFF"), 15U);
  EXPECT_EQ(speechTokensFor("a\x80"
                            "b"),
            3U + 15U + 3U);
  EXPECT_EQ(speechTokensFor("\xE4\xB8"), 30U);          // cut short
  EXPECT_EQ(speechTokensFor("\xC0\xAF"), 30U);          // overlong
  EXPECT_EQ(speechTokensFor("\xE0\x80\xA0"), 45U);      // overlong space
  EXPECT_EQ(speechTokensFor("\xED\xA0\x80"), 45U);      // a surrogate
  EXPECT_EQ(speechTokensFor("\xF4\x90\x80\x80"), 60U);  // past U+10FFFF
  EXPECT_EQ(speechTokensFor("\xE4\xB8 9"), 30U + 24U);
}

TEST(TtsLengthLimit, ASumPastTheLargestCountStaysThere) {
  EXPECT_EQ(detail::toTokenCount(0), 0U);
  EXPECT_EQ(detail::toTokenCount(kMost), kMost);
  EXPECT_EQ(detail::toTokenCount(uint64_t{kMost} + 1), kMost);
  EXPECT_EQ(detail::toTokenCount(std::numeric_limits<uint64_t>::max()), kMost);
  // A long text is summed in 64 bits: two million digits.
  EXPECT_EQ(speechTokensFor(std::string(2000000, '7')), 48000000U);
}

TEST(TtsLengthLimit, OffLeavesTheFixedCapAlone) {
  EXPECT_EQ(limitFor(0, 150, 6000, "Hello, world! 42"), 0U);
  EXPECT_EQ(limitFor(0, 150, 0, ""), 0U);
}

TEST(TtsLengthLimit, ATextWithNothingToSayGetsTheBase) {
  EXPECT_EQ(limitFor(225, 150, 6000, ""), 150U);
  EXPECT_EQ(limitFor(225, 150, 6000, "  \n"), 150U);
  EXPECT_EQ(limitFor(100, 0, 6000, ""), 1U);  // never 0, which would mean off
}

TEST(TtsLengthLimit, GrowsWithWhatTheTextNeeds) {
  EXPECT_EQ(limitFor(100, 0, 6000, "abc"), 9U);
  EXPECT_EQ(limitFor(100, 150, 6000, "abc"), 159U);
  EXPECT_EQ(limitFor(200, 150, 6000, "abc"), 168U);
  EXPECT_EQ(limitFor(225, 150, 6000, "Hello, world. 12"), 483U);
  EXPECT_EQ(limitFor(225, 150, 6000, std::string(100, 'a')), 825U);
  // As many characters as "Hello, world. 12", far more to say.
  EXPECT_EQ(limitFor(225, 150, 6000, "4096 8192 16384."), 150U + 804U);
}

TEST(TtsLengthLimit, AFractionOfATokenRoundsUp) {
  EXPECT_EQ(limitFor(250, 0, 6000, "abc"), 23U);  // 22.5
  EXPECT_EQ(limitFor(150, 0, 6000, "a"), 5U);     // 4.5
  EXPECT_EQ(limitFor(101, 0, 6000, "a"), 4U);     // 3.03
  EXPECT_EQ(limitFor(300, 0, 6000, "a"), 9U);     // exact
}

TEST(TtsLengthLimit, NeverAboveTheFixedCap) {
  const std::string digits(300, '9');  // 7200 x 2.5 + 150
  EXPECT_EQ(limitFor(250, 150, 6000, digits), 6000U);
  EXPECT_EQ(limitFor(250, 150, 18150, digits), 18150U);
  EXPECT_EQ(limitFor(250, 150, 18149, digits), 18149U);
  EXPECT_EQ(limitFor(250, 7000, 6000, ""), 6000U);  // a base above the cap
}

TEST(TtsLengthLimit, WithoutAFixedCapOnlyTheTextLimits) {
  EXPECT_EQ(limitFor(250, 150, 0, std::string(300, '9')), 18150U);
  // Computed in 64 bits and held at the largest count.
  EXPECT_EQ(limitFor(kMost, kMost, 0, "9"), kMost);
  EXPECT_EQ(limitFor(kMost, 0, 0, std::string(2000000, '7')), kMost);
  EXPECT_EQ(limitFor(kMost, kMost, 6000, "9"), 6000U);
}

}  // namespace
}  // namespace tt::utils::tts_length_limit
