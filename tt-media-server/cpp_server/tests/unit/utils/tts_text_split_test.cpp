// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/tts_text_split.hpp"

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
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

// A byte outside any well-formed sequence is one unknown character, whatever
// its value. Taken as the code point of that value, a lone 0x85 or 0xA0 (a
// line break and a no-break space in Latin-1) would be whitespace, and
// whitespace at a cut is dropped. (It is nothing to speak either, so a piece
// that would hold only such a byte joins its neighbour.)
TEST(TtsTextSplit, AStrayByteIsNeverTakenForWhitespace) {
  using Pieces = std::vector<std::string>;
  const std::string nel = "\x85";
  const std::string nbsp = "\xA0";
  EXPECT_EQ(splitText(nel, 1), Pieces{nel});
  EXPECT_EQ(splitText(nbsp, 1), Pieces{nbsp});
  EXPECT_EQ(splitText("e" + nel, 1), Pieces{"e" + nel});
  EXPECT_EQ(splitText("ab" + nbsp + "cd", 2), (Pieces{"ab", nbsp + "c", "d"}));
  EXPECT_EQ(splitText(nel + " one two " + nbsp, 5),
            (Pieces{nel + " one", "two " + nbsp}));
}

// Bytes that look like a sequence and are not one: overlong forms (of a
// space, of U+0085, of U+00A0), a surrogate, a value past U+10FFFF, and
// sequences cut short. Each of their bytes is a character of its own; read as
// one character, the overlong ones would be whitespace and vanish at a cut,
// and each of the others would count as one character where it is several.
TEST(TtsTextSplit, IllFormedSequencesComeBackByteForByte) {
  using Pieces = std::vector<std::string>;
  const std::vector<std::string> bad = {
      "\xE0\x80\xA0", "\xE0\x82\x85",     "\xE0\x82\xA0", "\xF0\x80\x80\xA0",
      "\xED\xA0\x80", "\xF4\x90\x80\x80", "\xC0\xA0",     "\xC1\xBF",
      "\xC2",         "\xE2\x82",         "\xF0\x9F\x98", "\xF5\x80",
      "\xFF",         "\x80\xBF"};
  for (const auto& b : bad) {
    // One character over the limit only if every byte counts as one.
    EXPECT_EQ(splitText("a" + b + "a", b.size() + 1), (Pieces{"a" + b, "a"}))
        << "bytes of " << b.size();
    const std::string text = "ab" + b + "cd" + b;
    for (const size_t limit : {1u, 2u, 3u, 4u, 5u}) {
      std::string joined;
      for (const auto& p : splitText(text, limit)) {
        EXPECT_FALSE(p.empty());
        joined += p;
      }
      EXPECT_EQ(joined, text) << "limit " << limit;
    }
  }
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

// A text of about `chars` characters built by repeating `parts` in an order
// that does not repeat with them, so that sentence ends fall differently in
// every piece.
std::string longText(const std::vector<std::string>& parts, size_t chars) {
  std::string text;
  uint32_t x = 12345;
  while (codePoints(text) < chars) {
    x = x * 1103515245u + 12345u;
    text += parts[(x >> 16) % parts.size()];
  }
  return text;
}

// FNV-1a over the pieces, each followed by a byte no piece contains.
uint64_t digest(const std::vector<std::string>& pieces) {
  uint64_t h = 14695981039346656037ull;
  auto add = [&h](unsigned char c) {
    h ^= c;
    h *= 1099511628211ull;
  };
  for (const auto& p : pieces) {
    for (const char c : p) {
      add(static_cast<unsigned char>(c));
    }
    add(0);
  }
  return h;
}

struct LongCase {
  const char* name;
  std::vector<std::string> parts;
  size_t limit;
  size_t pieces;
  uint64_t digest;
};

// The pieces of long texts, pinned as a count and a digest taken before a
// cut stopped looking at the whole rest of the text. A change to where texts
// are cut shows up here.
TEST(TtsTextSplit, LongTextsAreCutWhereTheyWereBefore) {
  const std::vector<std::string> prose = {
      "The committee met on Tuesday to review the plan. ",
      "Nobody expected the result, least of all Dr. Adams. ",
      "\"Is that everything?\" she asked. ",
      "It cost 3.50 at the time; now it is closer to 12. ",
      "He paused... then went on. ",
      "Rain fell all night, and by morning the river had risen two feet "
      "above the old mark on the bridge. ",
      "Yes. ",
      "(This one is in brackets.) ",
      "The U.S. team, i.e. the visitors, won.\n\n",
      "What then?! "};
  const std::vector<std::string> dense = {"a. ",  "No. ",     "ok! ",
                                          "b.c ", "\"so.\" ", "e.g. "};
  const std::vector<std::string> noEnds = {"lorem ", "ipsum, ", "dolor; ",
                                           "sit ",   "amet: ",  "3.14 "};
  const std::vector<std::string> runs = {
      "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
      "a.b.c.d.e.f.g.h.i.j.k.l.m.n.o.p.q.r.s.t.u.v.w.x.y.z.", " ", "x, "};
  const std::vector<std::string> mixed = {"\xE4\xB8\x96\xE7\x95\x8C",
                                          "\xE3\x80\x82",
                                          "caf\xC3\xA9. ",
                                          "\xE2\x80\x9CHi.\xE2\x80\x9D ",
                                          "\xF0\x9F\x98\x80 ",
                                          "ni\xC3\xB1o, ",
                                          "\xE2\x80\xA6 "};
  const std::vector<LongCase> cases = {
      {"prose", prose, 40, 199, 0x2bb577dcb7d61521ull},
      {"prose", prose, 250, 27, 0xe4ca1967ea4af279ull},
      {"prose", prose, 450, 14, 0xbfb63ec6d2eb4333ull},
      {"dense", dense, 40, 177, 0x6b5005390fb142feull},
      {"dense", dense, 250, 25, 0xc5aba8e3e237e2beull},
      {"no ends", noEnds, 40, 176, 0x5a016572ba801075ull},
      {"no ends", noEnds, 250, 25, 0x33d13e2c3903f555ull},
      {"runs", runs, 40, 170, 0x18bf434e9968e227ull},
      {"runs", runs, 250, 38, 0x914b511df5c97d27ull},
      {"mixed", mixed, 40, 171, 0xdff79ee27a4a0f2bull},
      {"mixed", mixed, 250, 25, 0x98a098650d3c4e2bull},
      {"mixed", mixed, 450, 14, 0xf46475926d1eb94bull}};
  for (const auto& c : cases) {
    const std::string text = longText(c.parts, 6000);
    const auto pieces = splitText(text, c.limit);
    expectWellFormed(text, c.limit, pieces);
    EXPECT_EQ(pieces.size(), c.pieces) << c.name << " at " << c.limit;
    EXPECT_EQ(digest(pieces), c.digest) << c.name << " at " << c.limit;
  }
}

// The model gives a piece that holds only a symbol (a smiley, an asterisk, a
// quote, a dash, an emoji) a short sound of its own, or no audio at all. Such
// a piece is never sent: it joins the piece before it, with the text between
// them as it was.
TEST(TtsTextSplit, APieceWithNothingToSpeakJoinsThePieceBeforeIt) {
  using Pieces = std::vector<std::string>;
  EXPECT_EQ(splitText("Well. \"...\" Fine then, go.", 12),
            (Pieces{"Well. \"...\"", "Fine then,", "go."}));
  EXPECT_EQ(splitText("aaaaaaaaaa  --\n bbbbbbbbbb", 10),
            (Pieces{"aaaaaaaaaa  --", "bbbbbbbbbb"}));
  // At the end of the text, after a sentence that fills its piece: a smiley,
  // an emoji, an emoji with a variation selector, an asterisk.
  const std::string sentence = "Yes, it is good now.";  // 20 characters
  for (const std::string tail :
       {":)", "\xF0\x9F\x98\x80", "\xE2\x9D\xA4\xEF\xB8\x8F", "*"}) {
    EXPECT_EQ(splitText(sentence + " " + tail, 20),
              Pieces{sentence + " " + tail});
    EXPECT_EQ(splitText("One. " + sentence + " " + tail, 20),
              (Pieces{"One.", sentence + " " + tail}));
  }
  // Several in a row all join the same piece.
  EXPECT_EQ(splitText("First part is here. ... ... ... ... ... ... ... ... "
                      "Second part is here.",
                      20),
            (Pieces{"First part is here. ... ... ... ... ... ... ... ...",
                    "Second part is here."}));
}

// The first piece has no piece before it: it joins the one after it.
TEST(TtsTextSplit, AFirstPieceWithNothingToSpeakJoinsThePieceAfterIt) {
  using Pieces = std::vector<std::string>;
  EXPECT_EQ(splitText("!!!!!!!!!! abc def", 10), Pieces{"!!!!!!!!!! abc def"});
  EXPECT_EQ(splitText("----------  abcdefghij klmnopqrst", 10),
            (Pieces{"----------  abcdefghij", "klmnopqrst"}));
  EXPECT_EQ(splitText("***** ***** abcde fghij", 5),
            (Pieces{"***** ***** abcde", "fghij"}));
}

// No piece of such a text can be spoken, so there is nothing to join it to:
// it comes back whole, as a text under the limit does.
TEST(TtsTextSplit, ATextWithNothingToSpeakStaysOnePiece) {
  using Pieces = std::vector<std::string>;
  const std::string smileys = ":) :) :) :) :) :) :) :) :) :)";
  EXPECT_EQ(splitText(smileys, 16), Pieces{smileys});
  std::string dots;
  for (int i = 0; i < 100; ++i) {
    dots += "... ";
  }
  EXPECT_EQ(splitText(dots, 40), Pieces{dots.substr(0, dots.size() - 1)});
  EXPECT_EQ(splitText(" :) ", 20), Pieces{":)"});
}

// What counts as something to speak: a letter or a digit of any script. An
// underscore, an accent on nothing, a byte that is not valid UTF-8, a
// private-use character and punctuation of any script do not.
TEST(TtsTextSplit, LettersAndDigitsOfAnyScriptAreSomethingToSpeak) {
  using Pieces = std::vector<std::string>;
  for (const std::string spoken :
       {"x", "42", "\xE4\xBD\xA0\xE5\xA5\xBD", "\xD0\xB6\xD1\x83\xD0\xBA",
        "\xD9\xA4\xD9\xA2", "\xEF\xBC\x97", "\xC3\xA9"}) {
    EXPECT_EQ(splitText("abcde " + spoken, 5), (Pieces{"abcde", spoken}));
    EXPECT_EQ(splitText("***** " + spoken, 5), Pieces{"***** " + spoken});
  }
  for (const std::string silent :
       {"___", "\xCC\x81\xCC\x81", "\xFF\xFE", "\xE2\x80\x94", "\"", "\xC2\xA9",
        "\xE3\x80\x82", "\xF0\x9F\x91\x8D\xF0\x9F\x8F\xBD", "\xE3\x83\xBB",
        "\xD8\x9F", "\xEF\xBF\xA5", "\xEE\x80\x80"}) {
    EXPECT_EQ(splitText("abcde " + silent, 5), Pieces{"abcde " + silent});
  }
}

// Whatever is joined, the pieces are the text: in order, each one a stretch
// of it, with only whitespace between them. A piece is over the limit only
// by what was joined to it, and no piece of several has nothing to speak.
TEST(TtsTextSplit, JoinedPiecesAreStillTheTextAndNothingElse) {
  const std::vector<std::string> parts = {"word ",
                                          ":) ",
                                          "*** ",
                                          "\"...\" ",
                                          "A sentence here. ",
                                          "-- ",
                                          "\xF0\x9F\x98\x80 ",
                                          "no. ",
                                          "(!) ",
                                          "\xE2\x80\xA6 ",
                                          "\n\n"};
  for (const size_t limit : {3u, 5u, 12u, 40u}) {
    const std::string text = longText(parts, 3000);
    const auto pieces = splitText(text, limit);
    ASSERT_GT(pieces.size(), 1u);
    size_t at = 0;
    for (const auto& p : pieces) {
      ASSERT_FALSE(p.empty());
      while (at < text.size() && (text[at] == ' ' || text[at] == '\n')) {
        ++at;
      }
      ASSERT_EQ(text.compare(at, p.size(), p), 0) << "limit " << limit;
      at += p.size();
      bool spoken = false;
      size_t first = p.size();
      size_t last = 0;
      for (size_t i = 0; i < p.size(); ++i) {
        const auto c = static_cast<unsigned char>(p[i]);
        if ((c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') ||
            (c >= 'A' && c <= 'Z')) {
          spoken = true;
          first = std::min(first, i);
          last = i;
        }
      }
      EXPECT_TRUE(spoken) << "\"" << p << "\" at limit " << limit;
      // From its start (its first letter, for the first piece) to its last
      // letter a piece is what a cut gave: inside the limit.
      const size_t from = &p == &pieces.front() ? first : 0;
      EXPECT_LE(codePoints(p.substr(from, last + 1 - from)), limit) << p;
    }
    EXPECT_EQ(text.find_first_not_of(" \n", at), std::string::npos);
  }
}

// A text in which every piece has something to speak is cut exactly where it
// was before pieces could be joined, symbols and emoji inside it or not: the
// counts and digests here were taken before that change.
TEST(TtsTextSplit, TextsWithSomethingToSpeakInEveryPieceAreCutAsBefore) {
  const std::vector<std::string> symbols = {
      "Good :) day. ",
      "(note) \xE2\x80\x94 yes! ",
      "\xF0\x9F\x98\x80 smile, ",
      "*bold* word; ",
      "\"...\" she said. ",
      "a_b c-d e/f. ",
      "50% off \xE2\x9D\xA4\xEF\xB8\x8F today... ",
      "#tag @name: ok?\n"};
  const std::vector<LongCase> cases = {
      {"symbols", symbols, 40, 192, 0xb85d10a4626441abull},
      {"symbols", symbols, 250, 26, 0xb44439d54f7004b1ull},
      {"symbols", symbols, 450, 14, 0x878654f802b088ebull}};
  for (const auto& c : cases) {
    const std::string text = longText(c.parts, 6000);
    const auto pieces = splitText(text, c.limit);
    expectWellFormed(text, c.limit, pieces);
    EXPECT_EQ(pieces.size(), c.pieces) << c.name << " at " << c.limit;
    EXPECT_EQ(digest(pieces), c.digest) << c.name << " at " << c.limit;
  }
  // A symbol that a cut leaves at the head of a piece with words in it is
  // not a piece of its own, and stays where it was.
  using Pieces = std::vector<std::string>;
  EXPECT_EQ(splitText("Yes, it is good now. :) Yes, it is good now.", 20),
            (Pieces{"Yes, it is good now.", ":) Yes,", "it is good now."}));
}

// The split runs on the connection's thread, for texts of any length: its
// cost must grow with the length of the text and not with its square. The
// worst kind of text, a sentence end every three characters, took tens of
// seconds at this length before each cut was bounded; the bound here is
// hundreds of times what it takes now.
TEST(TtsTextSplit, AVeryLongTextIsSplitInLinearTime) {
  constexpr size_t kChars = 300000;
  constexpr size_t kLimit = 40;
  std::string text;
  text.reserve(kChars);
  while (text.size() < kChars) {
    text += "a. ";
  }
  const auto start = std::chrono::steady_clock::now();
  const auto pieces = splitText(text, kLimit);
  const auto took = std::chrono::steady_clock::now() - start;
  EXPECT_LT(std::chrono::duration<double>(took).count(), 5.0);

  // Every cut takes thirteen sentences: 39 characters, the last a space.
  ASSERT_EQ(pieces.size(), (kChars + 38) / 39);
  size_t kept = 0;
  for (const auto& p : pieces) {
    EXPECT_FALSE(p.empty());
    EXPECT_LE(p.size(), kLimit);
    kept += withoutSpaces(p).size();
  }
  EXPECT_EQ(kept, withoutSpaces(text).size());
}

}  // namespace
}  // namespace tt::utils::tts_split
