// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/tts_text_split.hpp"

#include <gtest/gtest.h>

#include <cstddef>
#include <string>
#include <vector>

namespace tt::utils::tts_split {
namespace {

size_t codePoints(const std::string& s) {
  size_t n = 0;
  for (const char c : s) {
    n += (static_cast<unsigned char>(c) & 0xC0) != 0x80;
  }
  return n;
}

std::string withoutSpaces(const std::string& s) {
  std::string out;
  for (const char c : s) {
    if (c != ' ' && c != '\n' && c != '\t') {
      out.push_back(c);
    }
  }
  return out;
}

// Every piece fits, no piece is empty, and nothing but whitespace between
// pieces is lost.
void expectWellFormed(const std::string& text, size_t limit,
                      const std::vector<std::string>& pieces) {
  std::string joined;
  for (const auto& p : pieces) {
    EXPECT_FALSE(p.empty()) << text;
    EXPECT_LE(codePoints(p), limit)
        << "piece \"" << p << "\" of \"" << text << "\"";
    joined += p;
  }
  EXPECT_EQ(withoutSpaces(joined), withoutSpaces(text));
}

struct Case {
  size_t limit;
  const char* text;
  std::vector<std::string> pieces;
};

// Hand-written texts with the pieces the reference splitter (the script the
// client-side measurement used) gives for them. The C++ splitter must cut
// every one of them in the same places, odd cuts included: the measured
// numbers are for these cuts.
const std::vector<Case>& referenceCases() {
  static const std::vector<Case> cases = {
      {60, "Short text stays whole.", {"Short text stays whole."}},
      {60,
       "  Padded text under the limit.  ",
       {"Padded text under the limit."}},
      {50,
       "The first sentence is here. The second one follows it. A third closes "
       "the paragraph. Then a fourth one arrives late.",
       {"The first sentence is here.", "The second one follows it.",
        "A third closes the paragraph.", "Then a fourth one arrives late."}},
      {45,
       "Dr. Smith met Mr. Jones at noon. They spoke about the plan, e.g. the "
       "budget and the dates. It went well.",
       {"Dr. Smith met Mr. Jones at noon.", "They spoke about the plan,",
        "e.g. the budget and the dates. It went well."}},
      {40,
       "The value rose to 3.5 percent last year. It may reach 4.25 percent "
       "soon. Nobody knows for sure.",
       {"The value rose to 3.5 percent last year.",
        "It may reach 4.25 percent soon.", "Nobody knows for sure."}},
      {35,
       "J. R. Tolman wrote the note. A. B. signed it. The clerk filed it at "
       "once and went home.",
       {"J. R. Tolman wrote the note.", "A. B. signed it.",
        "The clerk filed it at once and went", "home."}},
      {30,
       "Wait... is that right? Yes! It is. \"Stop!\" she said. Then she left "
       "the room quietly.",
       {"Wait... is that right? Yes!", "It is. \"Stop!\" she said.",
        "Then she left the room", "quietly."}},
      {32,
       "He said \u201cgo now.\u201d She asked \u2018why?\u2019 Nobody "
       "answered\u2026 The door closed behind them both.",
       {"He said \u201cgo now.\u201d", "She asked \u2018why?\u2019",
        "Nobody answered\u2026", "The door closed behind them", "both."}},
      {40,
       "one long clause without any stop, but with commas, and more commas; "
       "and a semicolon: then a colon, done",
       {"one long clause without any stop,",
        "but with commas, and more commas;",
        "and a semicolon: then a colon, done"}},
      {30,
       "a run of plain words with no marks at all just spaces between them "
       "going on and on until the end",
       {"a run of plain words with no", "marks at all just spaces",
        "between them going on and on", "until the end"}},
      {20,
       "Abcdefghijklmnopqrstuvwxyzabcdefghijklmnopqrstuvwxyzabcdefghij then "
       "words",
       {"Abcdefghijklmnopqrst", "uvwxyzabcdefghijklmn", "opqrstuvwxyzabcdefgh",
        "ij then words"}},
      {40,
       "Caf\u00e9 au lait co\u00fbte cher. L'\u00e9t\u00e9 est chaud \u00e0 "
       "Paris. Les gens partent \u00e0 la mer. Ils reviennent en septembre.",
       {"Caf\u00e9 au lait co\u00fbte cher.",
        "L'\u00e9t\u00e9 est chaud \u00e0 Paris.",
        "Les gens partent \u00e0 la mer.", "Ils reviennent en septembre."}},
      {30,
       "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440. "
       "\u042d\u0442\u043e \u0442\u0435\u0441\u0442. \u041c\u044b "
       "\u0434\u0435\u043b\u0438\u043c \u0442\u0435\u043a\u0441\u0442 "
       "\u043d\u0430 \u0447\u0430\u0441\u0442\u0438. \u0412\u0441\u0451 "
       "\u0445\u043e\u0440\u043e\u0448\u043e.",
       {"\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440. "
        "\u042d\u0442\u043e \u0442\u0435\u0441\u0442.",
        "\u041c\u044b \u0434\u0435\u043b\u0438\u043c "
        "\u0442\u0435\u043a\u0441\u0442 \u043d\u0430 "
        "\u0447\u0430\u0441\u0442\u0438.",
        "\u0412\u0441\u0451 \u0445\u043e\u0440\u043e\u0448\u043e."}},
      {30,
       "Line one ends here.\nLine two ends here.\n\nA new paragraph starts. It "
       "has two sentences.",
       {"Line one ends here.", "Line two ends here.", "A new paragraph starts.",
        "It has two sentences."}},
      {38,
       "Prices: 1.5, 2.75 and 10.0 units. See item no. 4 for details. The list "
       "ends, i.e. there is no more. Thanks.",
       {"Prices: 1.5, 2.75 and 10.0 units.", "See item no. 4 for details.",
        "The list ends, i.e. there is no more.", "Thanks."}},
      {20,
       "Is it? Really?! Yes!!! Absolutely. (It was.) [Noted.] Fine.",
       {"Is it? Really?!", "Yes!!! Absolutely.", "(It was.)",
        "[Noted.] Fine."}},
      {36,
       "We met at St. Mary's at 9 a.m. sharp. The vs. match began later. "
       "Everyone left by ten.",
       {"We met at St. Mary's at 9 a.m.", "sharp. The vs. match began later.",
        "Everyone left by ten."}},
      {40,
       "Exactly forty characters, end here now. Next sentence goes on.",
       {"Exactly forty characters, end here now.", "Next sentence goes on."}},
      {39,
       "Exactly forty characters, end here now.  Next sentence goes on.",
       {"Exactly forty characters,", "end here now.  Next sentence goes on."}},
      {12,
       "A. B. C. D. E. F. G. H. I. J. K. L. M. N. O. P.",
       {"A. B. C. D.", "E. F. G. H.", "I. J. K. L.", "M. N. O. P."}},
  };
  return cases;
}

TEST(TtsTextSplit, CutsLikeTheReferenceSplitter) {
  for (const auto& c : referenceCases()) {
    const auto pieces = splitText(c.text, c.limit);
    EXPECT_EQ(pieces, c.pieces) << "limit " << c.limit << ": " << c.text;
    if (codePoints(c.text) > c.limit) {
      expectWellFormed(c.text, c.limit, pieces);
    }
  }
}

TEST(TtsTextSplit, TextAtOrUnderTheLimitComesBackWhole) {
  EXPECT_EQ(splitText("One sentence. Two sentences.", 28),
            std::vector<std::string>{"One sentence. Two sentences."});
  EXPECT_EQ(splitText("One sentence. Two sentences.", 1000),
            std::vector<std::string>{"One sentence. Two sentences."});
}

TEST(TtsTextSplit, LimitZeroMeansNoSplit) {
  const std::string text = "First sentence here. Second sentence here.";
  EXPECT_EQ(splitText(text, 0), std::vector<std::string>{text});
}

TEST(TtsTextSplit, OneCharacterOverTheLimitSplitsInTwo) {
  EXPECT_EQ(splitText("One sentence. Two sentences.", 27),
            (std::vector<std::string>{"One sentence.", "Two sentences."}));
}

TEST(TtsTextSplit, PrefersTheSentenceEndNearestAnEvenShare) {
  // 20 + 1 + 20 + 1 + 20 = 62 characters, limit 60: two pieces, an even share
  // of 31. The sentence ends are at 21 and 42 (each counts the space after
  // it); 21 is nearer, so the cut goes there even though 42 also fits.
  const std::string text =
      "Aaaa bbbb cccc dddd. Eeee ffff gggg hhhh. Iiii jjjj kkkk llll.";
  EXPECT_EQ(
      splitText(text, 60),
      (std::vector<std::string>{"Aaaa bbbb cccc dddd.",
                                "Eeee ffff gggg hhhh. Iiii jjjj kkkk llll."}));
}

TEST(TtsTextSplit, NeverCutsInsideADecimalOrAfterAnAbbreviation) {
  // No sentence end here at all: "Dr.", "Mr." and "St." are abbreviations and
  // "3.5" has no space after its period. So the cut falls back to a space.
  EXPECT_EQ(
      splitText(
          "Dr. Lee paid 3.5 units to Mr. Ray at the St. Paul office today.",
          40),
      (std::vector<std::string>{"Dr. Lee paid 3.5 units to Mr. Ray at the",
                                "St. Paul office today."}));
}

TEST(TtsTextSplit, NeverCutsInsideAWordWhenThereIsASpace) {
  EXPECT_EQ(
      splitText(
          "averyveryverylongword anotherverylongword yetanotherlongword end",
          25),
      (std::vector<std::string>{"averyveryverylongword", "anotherverylongword",
                                "yetanotherlongword end"}));
}

TEST(TtsTextSplit, NeverCutsInsideAUtf8Sequence) {
  // Two-byte letters only: every byte-level cut that is not on an even byte
  // would split one.
  std::string text;
  for (int i = 0; i < 40; ++i) {
    text += "\u00e9";
  }
  const auto pieces = splitText(text, 15);
  ASSERT_EQ(pieces.size(), 3u);
  for (const auto& p : pieces) {
    EXPECT_EQ(p.size() % 2, 0u);
    EXPECT_LE(codePoints(p), 15u);
  }
}

TEST(TtsTextSplit, InvalidUtf8ComesBackByteForByte) {
  std::string text =
      "Bad \xff byte here. And \xc3 a cut sequence. Then the end of it.";
  const auto pieces = splitText(text, 25);
  expectWellFormed(text, 25, pieces);
}

TEST(TtsTextSplit, LongTextsStayInsideTheLimit) {
  std::string text;
  for (int i = 0; i < 200; ++i) {
    text += (i % 7 == 6)
                ? "Sentence number " + std::to_string(i) + " ends here. "
                : "word" + std::to_string(i) + ", ";
  }
  for (const size_t limit : {40u, 97u, 250u, 450u}) {
    const auto pieces = splitText(text, limit);
    EXPECT_GE(pieces.size(), (codePoints(text) + limit - 1) / limit);
    expectWellFormed(text, limit, pieces);
  }
}

}  // namespace
}  // namespace tt::utils::tts_split
