// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

// Cuts a long text into pieces that the TTS model speaks one after another.
//
// Long texts are spoken worse than short ones: the further a text runs, the
// more words the model drops, and some long texts stop well before their end.
// Pieces of a few hundred characters avoid both, so the service can send a
// long text as a chain of pieces on one stream (TTS_SPLIT_CHARS).
//
// The rule:
//   * A text at or under the limit comes back whole (trimmed).
//   * Otherwise the text is cut into n = ceil(length / limit) pieces of about
//     equal length. Each cut is at the sentence end nearest to an even share
//     of what is left, and no piece is longer than the limit.
//   * A stretch with no sentence end inside the limit is cut after its last
//     clause mark (; : ,), then at its last space. A run of characters longer
//     than the limit with no space in it is cut at the limit.
//   * A sentence end is . ! ? or an ellipsis, optionally followed by closing
//     quotes or brackets, and then whitespace. A period inside a number (3.5)
//     is never followed by whitespace, so it is not one. Neither is a period
//     after a known abbreviation (Dr. e.g.) or after a single letter (an
//     initial).
//   * Chinese and Japanese put no space after a mark. Their sentence marks
//     (U+3002 U+FF01 U+FF1F U+FF0E) end a sentence, and their clause marks
//     (U+FF0C U+3001 U+FF1B U+FF1A) a clause, wherever they stand: the cut
//     is right after the mark and the closing quotes or brackets behind it.
//     A wide full stop between two digits is part of a number. A text with
//     none of these eight characters is cut as if this rule were not here.
//   * A piece with nothing to speak on its own (no letter and no digit of any
//     script: only punctuation, symbols or emoji) is not sent as a piece. The
//     model gives such a piece a short sound of its own or no audio at all,
//     so it is joined to the piece before it, or to the piece after it when
//     it is the first. The joined piece is the text from the start of the one
//     to the end of the other, and it is longer than the limit by what was
//     joined to it: this is the one case of a piece over the limit. A text
//     with nothing to speak anywhere comes back as one piece.
//
// Lengths count Unicode code points, not bytes, and a cut never falls inside
// a UTF-8 sequence. Pieces are trimmed; whitespace between pieces is dropped,
// nothing else is. Character classes follow Python's: whitespace is the
// Unicode whitespace set, and a word character is a letter, a digit or '_'.
// Outside ASCII a word character is approximated as anything that is not
// whitespace, punctuation or a symbol, which only matters for telling an
// abbreviation or an initial from a sentence end. What can be spoken is a
// letter or a digit: exact in ASCII, and outside it a word character that is
// not a mark on another character, a stand-in for an invalid byte or one of
// a short list of punctuation marks (see isSpoken).
namespace tt::utils::tts_split {

namespace detail {

struct CodePoint {
  char32_t value;
  size_t byte;  // offset of its first byte in the text
};

// Decodes the UTF-8 sequence that starts at text[i]; len gets its length in
// bytes. A byte that does not start a well-formed sequence becomes one
// replacement character of one byte, so the text is still cut only between
// whole sequences and comes back byte for byte. That covers a stray
// continuation byte, a lead byte without its continuation bytes, an overlong
// form, a surrogate and a value past U+10FFFF: none of them is ever read as
// the code point its bits spell, which could be whitespace.
inline char32_t decodeAt(std::string_view text, size_t i, size_t& len) {
  const auto b0 = static_cast<unsigned char>(text[i]);
  len = 1;
  char32_t cp = b0;
  if (b0 >= 0xC2 && b0 <= 0xDF) {
    len = 2;
    cp = b0 & 0x1F;
  } else if (b0 >= 0xE0 && b0 <= 0xEF) {
    len = 3;
    cp = b0 & 0x0F;
  } else if (b0 >= 0xF0 && b0 <= 0xF4) {
    len = 4;
    cp = b0 & 0x07;
  }
  bool valid = b0 < 0x80 || (len > 1 && i + len <= text.size());
  for (size_t k = 1; valid && k < len; ++k) {
    const auto b = static_cast<unsigned char>(text[i + k]);
    if ((b & 0xC0) != 0x80) {
      valid = false;
    } else {
      cp = (cp << 6) | (b & 0x3F);
    }
  }
  if (valid && len == 3) {
    valid = cp >= 0x800 && (cp < 0xD800 || cp > 0xDFFF);
  } else if (valid && len == 4) {
    valid = cp >= 0x10000 && cp <= 0x10FFFF;
  }
  if (!valid) {
    len = 1;
    cp = 0xFFFD;
  }
  return cp;
}

inline std::vector<CodePoint> decode(std::string_view text) {
  std::vector<CodePoint> out;
  out.reserve(text.size());
  size_t i = 0;
  while (i < text.size()) {
    size_t len = 1;
    const char32_t cp = decodeAt(text, i, len);
    out.push_back({cp, i});
    i += len;
  }
  return out;
}

// Python's str.isspace() and re's \s for str patterns.
inline bool isSpace(char32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 ||
         c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200A) ||
         c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F ||
         c == 0x3000;
}

// Punctuation and symbol blocks outside ASCII: not word characters.
inline bool isNonAsciiMark(char32_t c) {
  if (c >= 0x80 && c <= 0xBF) {
    // Latin-1 punctuation and signs; a few of them are letters or digits.
    return !(c == 0xAA || c == 0xB2 || c == 0xB3 || c == 0xB5 || c == 0xB9 ||
             c == 0xBA || (c >= 0xBC && c <= 0xBE));
  }
  return c == 0xD7 || c == 0xF7 || (c >= 0x2000 && c <= 0x2BFF) ||
         (c >= 0x3000 && c <= 0x303F) || (c >= 0xFE30 && c <= 0xFE4F) ||
         (c >= 0xFF01 && c <= 0xFF0F) || (c >= 0xFF1A && c <= 0xFF20) ||
         (c >= 0xFF3B && c <= 0xFF40) || (c >= 0xFF5B && c <= 0xFF65) ||
         (c >= 0x1F000 && c <= 0x1FAFF);
}

inline bool isAsciiAlpha(char32_t c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

// Python's \w for str patterns (exact in ASCII, approximated outside it).
inline bool isWord(char32_t c) {
  if (c < 0x80) {
    return isAsciiAlpha(c) || (c >= '0' && c <= '9') || c == '_';
  }
  return !isSpace(c) && !isNonAsciiMark(c);
}

// Python's str.isalpha() for one character (approximated outside ASCII).
inline bool isAlpha(char32_t c) {
  if (c < 0x80) {
    return isAsciiAlpha(c);
  }
  return isWord(c) &&
         !(c == 0xB2 || c == 0xB3 || c == 0xB9 || (c >= 0xBC && c <= 0xBE));
}

// A letter or a digit of any script: something the model can speak. Exact in
// ASCII. Outside it, a word character that is not one of the things that are
// word characters here and cannot be spoken: combining accents, variation
// selectors (the tail of many emoji), tag and private-use characters, the
// replacement character of an invalid byte, and common punctuation outside
// the blocks isNonAsciiMark() lists (Arabic, Devanagari, the katakana middle
// dot, small and wide forms).
inline bool isSpoken(char32_t c) {
  if (c < 0x80) {
    return isAsciiAlpha(c) || (c >= '0' && c <= '9');
  }
  const bool silent =
      (c >= 0x300 && c <= 0x36F) || c == 0x60C || c == 0x61B || c == 0x61F ||
      c == 0x6D4 || c == 0x964 || c == 0x965 || c == 0x180E || c == 0x30FB ||
      (c >= 0xE000 && c <= 0xF8FF) || (c >= 0xFE00 && c <= 0xFE1F) ||
      (c >= 0xFE50 && c <= 0xFE6F) || c == 0xFEFF ||
      (c >= 0xFFE0 && c <= 0xFFFF) || c >= 0xE0000;
  return isWord(c) && !silent;
}

inline bool isSentenceMark(char32_t c) {
  return c == '.' || c == '!' || c == '?' || c == 0x2026;
}

inline bool isCloser(char32_t c) {
  return c == '"' || c == '\'' || c == 0x201D || c == 0x2019 || c == ')' ||
         c == ']';
}

inline bool isClauseMark(char32_t c) {
  return c == ';' || c == ':' || c == ',';
}

// The marks of Chinese and Japanese: no whitespace follows them.
inline bool isWideSentenceMark(char32_t c) {
  return c == 0x3002 || c == 0xFF01 || c == 0xFF1F || c == 0xFF0E;
}

inline bool isWideClauseMark(char32_t c) {
  return c == 0xFF0C || c == 0x3001 || c == 0xFF1B || c == 0xFF1A;
}

// Closing quotes and brackets that count after a wide mark only.
inline bool isWideCloser(char32_t c) {
  return c == 0x300D || c == 0x300F || c == 0xFF09;
}

inline bool isDigit(char32_t c) {
  return (c >= '0' && c <= '9') || (c >= 0xFF10 && c <= 0xFF19);
}

// A period after these is not a sentence end.
inline bool isAbbreviation(const std::u32string& w) {
  static const char* const kAbbreviations[] = {
      "mr",  "mrs", "ms", "dr", "prof", "st",  "vs",  "etc", "e.g",
      "i.e", "no",  "jr", "sr", "mt",   "inc", "ltd", "co"};
  for (const char* a : kAbbreviations) {
    const std::string_view s(a);
    if (s.size() == w.size()) {
      bool same = true;
      for (size_t i = 0; i < s.size() && same; ++i) {
        same = static_cast<char32_t>(s[i]) == w[i];
      }
      if (same) {
        return true;
      }
    }
  }
  return false;
}

// Positions just past each sentence end (its trailing whitespace included) in
// s[0, n).
inline std::vector<size_t> sentenceEnds(const std::vector<CodePoint>& s,
                                        size_t begin, size_t n) {
  // A wide sentence mark; a wide full stop between two digits is not one.
  auto wideMark = [&](size_t k) {
    const char32_t c = s[begin + k].value;
    return isWideSentenceMark(c) && !(c == 0xFF0E && k > 0 && k + 1 < n &&
                                      isDigit(s[begin + k - 1].value) &&
                                      isDigit(s[begin + k + 1].value));
  };
  auto mark = [&](size_t k) {
    return isSentenceMark(s[begin + k].value) || wideMark(k);
  };
  std::vector<size_t> out;
  size_t i = 0;
  while (i < n) {
    if (!mark(i)) {
      ++i;
      continue;
    }
    size_t j = i;
    bool wide = false;  // a wide mark among them: no whitespace is needed
    while (j < n && mark(j)) {
      wide = wide || wideMark(j);
      ++j;
    }
    while (j < n && (isCloser(s[begin + j].value) ||
                     (wide && isWideCloser(s[begin + j].value)))) {
      ++j;
    }
    if (!wide && (j == n || !isSpace(s[begin + j].value))) {
      i = j;  // no whitespace after the marks: not a sentence end
      continue;
    }
    while (j < n && isSpace(s[begin + j].value)) {
      ++j;
    }
    bool keep = true;
    if (s[begin + i].value == '.') {
      // The word in front of the period: letters, digits and periods, ending
      // where the period starts (or before one newline that ends that text).
      size_t end = i;
      if (end > 0 && s[begin + end - 1].value == '\n') {
        --end;
      }
      size_t start = end;
      while (start > 0 && (isWord(s[begin + start - 1].value) ||
                           s[begin + start - 1].value == '.')) {
        --start;
      }
      std::u32string w;
      for (size_t k = start; k < end; ++k) {
        char32_t c = s[begin + k].value;
        if (c >= 'A' && c <= 'Z') {
          c = c - 'A' + 'a';
        }
        w.push_back(c);
      }
      while (!w.empty() && w.back() == '.') {
        w.pop_back();
      }
      if (isAbbreviation(w) || (w.size() == 1 && isAlpha(w[0]))) {
        keep = false;
      }
    }
    if (keep) {
      out.push_back(j);
    }
    i = j;
  }
  return out;
}

// Where to cut s[begin, begin + n): at most limit + 1 (the +1 leaves room for
// the whitespace after the piece) and as near to target as a sentence end
// allows.
inline size_t cutAt(const std::vector<CodePoint>& s, size_t begin, size_t n,
                    size_t limit, double target) {
  // Only the first limit + 2 characters can matter. A cut is at most at
  // limit + 1, and each scan below takes a position only when the run of
  // closers and whitespace that leads to it has ended by then, which the
  // character at limit + 1 decides: a run that reaches the end of this
  // window is past the limit however far it goes on. Looking no further keeps
  // the cost of a cut independent of how much text follows it; without this a
  // long text costs its length squared.
  if (n > limit && n - limit > 2) {
    n = limit + 2;
  }
  bool found = false;
  size_t best = 0;
  double bestDistance = 0;
  // A cut at e leaves a piece of e characters less the whitespace that ends
  // it: one more than the limit only when there is whitespace to drop.
  auto fits = [&](size_t e) {
    return e <= (isSpace(s[begin + e - 1].value) ? limit + 1 : limit);
  };
  for (const size_t e : sentenceEnds(s, begin, n)) {
    if (!fits(e)) {
      break;
    }
    const double d = std::fabs(static_cast<double>(e) - target);
    if (!found || d < bestDistance) {
      found = true;
      best = e;
      bestDistance = d;
    }
  }
  if (found) {
    return best;
  }
  // The end of the last clause mark's whitespace (for a wide clause mark:
  // of its closers and whitespace, if any), then of the last whitespace run,
  // that ends inside the limit.
  for (const bool clause : {true, false}) {
    size_t last = 0;
    for (size_t i = 0; i < n;) {
      const char32_t c = s[begin + i].value;
      const bool wide = clause && isWideClauseMark(c);
      const bool starts = wide || (clause ? isClauseMark(c) && i + 1 < n &&
                                                isSpace(s[begin + i + 1].value)
                                          : isSpace(c));
      if (!starts) {
        ++i;
        continue;
      }
      size_t j = clause ? i + 1 : i;
      while (
          wide && j < n &&
          (isCloser(s[begin + j].value) || isWideCloser(s[begin + j].value))) {
        ++j;
      }
      while (j < n && isSpace(s[begin + j].value)) {
        ++j;
      }
      if (!fits(j)) {
        break;
      }
      last = j;
      i = j;
    }
    if (last > 0) {
      return last;
    }
  }
  return limit;
}

}  // namespace detail

inline std::vector<std::string> splitText(std::string_view text, size_t limit) {
  using detail::isSpace;
  const std::vector<detail::CodePoint> s = detail::decode(text);
  auto byteAt = [&](size_t i) {
    return i < s.size() ? s[i].byte : text.size();
  };
  struct Piece {
    size_t from;
    size_t to;    // s[from, to), trimmed
    bool spoken;  // has a letter or a digit
  };
  auto piece = [&](size_t from, size_t to) {
    while (from < to && isSpace(s[from].value)) {
      ++from;
    }
    while (to > from && isSpace(s[to - 1].value)) {
      --to;
    }
    bool spoken = false;
    for (size_t i = from; i < to && !spoken; ++i) {
      spoken = detail::isSpoken(s[i].value);
    }
    return Piece{from, to, spoken};
  };
  auto textOf = [&](const Piece& p) {
    return std::string(
        text.substr(byteAt(p.from), byteAt(p.to) - byteAt(p.from)));
  };
  size_t begin = 0;
  size_t end = s.size();
  while (begin < end && isSpace(s[begin].value)) {
    ++begin;
  }
  while (end > begin && isSpace(s[end - 1].value)) {
    --end;
  }
  if (limit == 0 || end - begin <= limit) {
    return {textOf(piece(begin, end))};
  }
  // The cuts, then the pieces with nothing to speak joined to a neighbour.
  // A piece keeps what the cuts gave it unless it or the piece next to it is
  // such a piece, so a text without one is split as if this rule were not
  // here.
  std::vector<Piece> pieces;
  auto add = [&](const Piece& p) {
    if (!pieces.empty() && !p.spoken) {
      pieces.back().to = p.to;  // joins the piece before it
    } else if (pieces.size() == 1 && !pieces[0].spoken) {
      pieces[0].to = p.to;  // the text began with such a piece: it joins this
      pieces[0].spoken = p.spoken;
    } else {
      pieces.push_back(p);
    }
  };
  while (end - begin > limit) {
    const size_t n = end - begin;
    const size_t parts = (n + limit - 1) / limit;
    const size_t k =
        detail::cutAt(s, begin, n, limit,
                      static_cast<double>(n) / static_cast<double>(parts));
    const Piece head = piece(begin, begin + k);
    begin += k;
    while (begin < end && isSpace(s[begin].value)) {
      ++begin;
    }
    if (head.from == head.to) {
      break;
    }
    add(head);
  }
  if (begin < end) {
    add(piece(begin, end));
  }
  std::vector<std::string> out;
  out.reserve(pieces.size());
  for (const Piece& p : pieces) {
    out.push_back(textOf(p));
  }
  return out;
}

}  // namespace tt::utils::tts_split
