// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// The UMT5 tokenizer of the Wan2.2 text encoder in plain C++ (no device, no Python, no protobuf): a reader of the sentencepiece model file
// (spiece.model), the sentencepiece text normalizer (the precompiled nmt_nfkc character map, with the double-array trie of darts-clone) and the
// unigram Viterbi encoder, plus the T5 wrapper (end-of-sequence token, padding to 512, truncation) and a subset of tt_dit's prompt_clean.
// The normalizer and the encoder follow google/sentencepiece (src/normalizer.cc, src/unigram_model.cc, Apache-2.0); darts.h is darts-clone (BSD).
//
// Not ported: BPE and character models, NFC/mojibake repair of ftfy (prompt_clean supports plain text, HTML entities, fullwidth
// ASCII, curly quotes and Latin ligatures), and the splitting of added special tokens such as <extra_id_0> that the Hugging Face wrapper does.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "darts.h"

namespace wantok {

struct Piece {
  std::string text;
  float score = 0.0f;
  int type = 1;  // 1 normal, 2 unknown, 3 control, 4 user defined, 5 unused, 6 byte
};

// ---- a reader of the protobuf wire format, only what ModelProto needs --------------------------------------------------------------------
struct PbReader {
  const uint8_t* p;
  const uint8_t* end;
  bool done() const { return p >= end; }
  uint64_t varint() {
    uint64_t v = 0;
    int shift = 0;
    while (p < end) {
      const uint8_t b = *p++;
      v |= static_cast<uint64_t>(b & 0x7f) << shift;
      if (!(b & 0x80)) return v;
      shift += 7;
    }
    throw std::runtime_error("tokenizer model: truncated varint");
  }
  std::pair<uint32_t, uint32_t> tag() {
    const uint64_t t = varint();
    return {static_cast<uint32_t>(t >> 3), static_cast<uint32_t>(t & 7)};
  }
  std::pair<const uint8_t*, size_t> bytes() {
    const uint64_t n = varint();
    if (p + n > end) throw std::runtime_error("tokenizer model: truncated field");
    const uint8_t* s = p;
    p += n;
    return {s, static_cast<size_t>(n)};
  }
  void skip(uint32_t wire) {
    if (wire == 0) varint();
    else if (wire == 1) p += 8;
    else if (wire == 2) bytes();
    else if (wire == 5) p += 4;
    else throw std::runtime_error("tokenizer model: unsupported wire type");
  }
};

struct NormalizerSpec {
  std::string charsmap;
  bool add_dummy_prefix = true;
  bool remove_extra_whitespaces = true;
  bool escape_whitespaces = true;
};

inline size_t one_char_len(const char* s) {
  return "\1\1\1\1\1\1\1\1\1\1\1\1\2\2\3\4"[(*s & 0xFF) >> 4];
}

class Tokenizer {
 public:
  explicit Tokenizer(const std::string& model_path) {
    std::ifstream f(model_path, std::ios::binary);
    if (!f) throw std::runtime_error("tokenizer: cannot open " + model_path);
    std::stringstream ss;
    ss << f.rdbuf();
    const std::string blob = ss.str();
    parse(blob);
    init_normalizer();
    init_unigram();
  }

  // sentencepiece's EncodeAsIds (no bos/eos): normalise, then the best unigram segmentation
  std::vector<int> encode(const std::string& text) const {
    const std::string normalized = normalize(text);
    return encode_normalized(normalized);
  }

  int unk_id() const { return unk_id_; }

  // the Hugging Face T5Tokenizer call of the Wan pipeline: padding="max_length", truncation, add_special_tokens; the eos id is 1, the pad id 0
  std::pair<std::vector<int32_t>, std::vector<int32_t>> encode_t5(const std::string& text, size_t max_length, int eos_id, int pad_id) const {
    auto ids = encode(text);
    if (ids.size() > max_length - 1) ids.resize(max_length - 1);
    ids.push_back(eos_id);
    std::vector<int32_t> tokens(max_length, pad_id), mask(max_length, 0);
    for (size_t i = 0; i < ids.size(); ++i) {
      tokens[i] = ids[i];
      mask[i] = 1;
    }
    return {tokens, mask};
  }

 private:
  std::vector<Piece> pieces_;
  NormalizerSpec nspec_;
  bool treat_whitespace_as_suffix_ = false;
  bool byte_fallback_ = false;
  int byte_ids_[256];
  int unk_id_ = -1;
  float min_score_ = 0.0f;
  // normalizer
  std::vector<uint32_t> trie_units_;
  std::string normalized_pool_;
  Darts::DoubleArray norm_trie_;
  bool has_norm_trie_ = false;
  std::vector<std::string> user_defined_;
  // unigram
  Darts::DoubleArray piece_trie_;

  void parse(const std::string& blob) {
    PbReader r{reinterpret_cast<const uint8_t*>(blob.data()), reinterpret_cast<const uint8_t*>(blob.data()) + blob.size()};
    while (!r.done()) {
      auto [field, wire] = r.tag();
      if (field == 1 && wire == 2) {
        auto [d, n] = r.bytes();
        PbReader pr{d, d + n};
        Piece pc;
        while (!pr.done()) {
          auto [f2, w2] = pr.tag();
          if (f2 == 1 && w2 == 2) {
            auto [s, m] = pr.bytes();
            pc.text.assign(reinterpret_cast<const char*>(s), m);
          } else if (f2 == 2 && w2 == 5) {
            uint32_t bits;
            std::memcpy(&bits, pr.p, 4);
            pr.p += 4;
            std::memcpy(&pc.score, &bits, 4);
          } else if (f2 == 3 && w2 == 0) {
            pc.type = static_cast<int>(pr.varint());
          } else {
            pr.skip(w2);
          }
        }
        pieces_.push_back(std::move(pc));
      } else if (field == 2 && wire == 2) {  // trainer_spec
        auto [d, n] = r.bytes();
        PbReader tr{d, d + n};
        while (!tr.done()) {
          auto [f2, w2] = tr.tag();
          if (f2 == 24 && w2 == 0) treat_whitespace_as_suffix_ = tr.varint() != 0;
          else if (f2 == 35 && w2 == 0) byte_fallback_ = tr.varint() != 0;
          else if (f2 == 3 && w2 == 0) { if (tr.varint() != 1) throw std::runtime_error("tokenizer: only unigram models are ported"); }
          else tr.skip(w2);
        }
      } else if (field == 3 && wire == 2) {  // normalizer_spec
        auto [d, n] = r.bytes();
        PbReader nr{d, d + n};
        while (!nr.done()) {
          auto [f2, w2] = nr.tag();
          if (f2 == 2 && w2 == 2) {
            auto [s, m] = nr.bytes();
            nspec_.charsmap.assign(reinterpret_cast<const char*>(s), m);
          } else if (f2 == 3 && w2 == 0) nspec_.add_dummy_prefix = nr.varint() != 0;
          else if (f2 == 4 && w2 == 0) nspec_.remove_extra_whitespaces = nr.varint() != 0;
          else if (f2 == 5 && w2 == 0) nspec_.escape_whitespaces = nr.varint() != 0;
          else nr.skip(w2);
        }
      } else {
        r.skip(wire);
      }
    }
    if (pieces_.empty()) throw std::runtime_error("tokenizer: the model has no pieces");
  }

  void init_normalizer() {
    for (const auto& p : pieces_)
      if (p.type == 4) user_defined_.push_back(p.text);
    const std::string& cm = nspec_.charsmap;
    if (cm.empty()) return;
    if (cm.size() <= 4) throw std::runtime_error("tokenizer: the character map is broken");
    uint32_t trie_size;
    std::memcpy(&trie_size, cm.data(), 4);
    if (trie_size >= cm.size() - 4 || trie_size < 1024 || (trie_size & 0x3FF) != 0) throw std::runtime_error("tokenizer: the character map trie is invalid");
    trie_units_.assign(trie_size / 4, 0);
    std::memcpy(trie_units_.data(), cm.data() + 4, trie_size);
    normalized_pool_.assign(cm.data() + 4 + trie_size, cm.size() - 4 - trie_size);
    if (normalized_pool_.empty() || normalized_pool_.back() != '\0') throw std::runtime_error("tokenizer: the normalized block is not terminated");
    norm_trie_.set_array(trie_units_.data(), trie_units_.size());
    has_norm_trie_ = true;
  }

  // the longest user defined symbol that starts the input (0 when none)
  size_t match_user_defined(const std::string& s, size_t pos) const {
    size_t best = 0;
    for (const auto& u : user_defined_)
      if (u.size() > best && s.compare(pos, u.size(), u) == 0) best = u.size();
    return best;
  }

  // Normalizer::NormalizePrefix: returns the normalised replacement and the number of input bytes consumed
  std::pair<std::string, size_t> normalize_prefix(const std::string& in, size_t pos) const {
    const size_t remaining = in.size() - pos;
    if (remaining == 0) return {"", 0};
    if (const size_t m = match_user_defined(in, pos)) return {in.substr(pos, m), m};
    size_t longest_length = 0, longest_value = 0;
    if (has_norm_trie_) {
      Darts::DoubleArray::result_pair_type results[256];
      const size_t n = std::min<size_t>(norm_trie_.commonPrefixSearch(in.data() + pos, results, 256, remaining), 256);
      for (size_t k = 0; k < n; ++k)
        if (longest_length == 0 || static_cast<size_t>(results[k].length) > longest_length) {
          longest_length = results[k].length;
          longest_value = results[k].value;
        }
    }
    if (longest_length == 0 || longest_length > remaining || longest_value >= normalized_pool_.size()) {
      // one valid UTF-8 character; a malformed byte becomes U+FFFD
      const unsigned char c = static_cast<unsigned char>(in[pos]);
      size_t len = one_char_len(in.data() + pos);
      bool valid = len <= remaining;
      if (valid && len > 1) {
        for (size_t k = 1; k < len; ++k)
          if ((static_cast<unsigned char>(in[pos + k]) & 0xC0) != 0x80) valid = false;
        (void)c;
      }
      if (!valid) return {"\xEF\xBF\xBD", 1};
      return {in.substr(pos, len), len};
    }
    return {std::string(normalized_pool_.c_str() + longest_value), longest_length};
  }

  // Normalizer::Normalize
  std::string normalize(const std::string& input_in) const {
    std::string normalized;
    if (input_in.empty()) return normalized;
    std::string input = input_in;
    size_t pos = 0;
    if (nspec_.remove_extra_whitespaces) {
      while (pos < input.size()) {
        auto p = normalize_prefix(input, pos);
        if (p.first != " ") break;
        pos += p.second;
      }
    }
    if (pos >= input.size()) return normalized;
    const std::string space_symbol = nspec_.escape_whitespaces ? "\xe2\x96\x81" : " ";
    if (!treat_whitespace_as_suffix_ && nspec_.add_dummy_prefix) normalized += space_symbol;
    bool is_prev_space = nspec_.remove_extra_whitespaces;
    while (pos < input.size()) {
      auto p = normalize_prefix(input, pos);
      std::string sp = p.first;
      size_t skip = 0;
      while (is_prev_space && skip < sp.size() && sp[skip] == ' ') ++skip;
      sp.erase(0, skip);
      if (!sp.empty()) {
        for (char c : sp) {
          if (c == ' ') normalized += space_symbol;
          else normalized += c;
        }
        is_prev_space = sp.back() == ' ';
      }
      pos += p.second;
      if (!nspec_.remove_extra_whitespaces) is_prev_space = false;
    }
    if (nspec_.remove_extra_whitespaces) {
      while (normalized.size() >= space_symbol.size() &&
             normalized.compare(normalized.size() - space_symbol.size(), space_symbol.size(), space_symbol) == 0)
        normalized.resize(normalized.size() - space_symbol.size());
    }
    if (treat_whitespace_as_suffix_ && nspec_.add_dummy_prefix) normalized += space_symbol;
    return normalized;
  }

  void init_unigram() {
    min_score_ = 3.4e38f;
    std::vector<std::pair<std::string, int>> keys;
    for (size_t i = 0; i < pieces_.size(); ++i) {
      const auto& p = pieces_[i];
      if (p.type == 1) min_score_ = std::min(min_score_, p.score);
      if (p.type == 2) unk_id_ = static_cast<int>(i);
      if (p.type == 1 || p.type == 4 || p.type == 5) {
        if (p.text.empty()) continue;
        keys.emplace_back(p.text, static_cast<int>(i));
      }
    }
    for (int& b : byte_ids_) b = -1;
    for (size_t i = 0; i < pieces_.size(); ++i) {
      const auto& p = pieces_[i];
      if (p.type == 6 && p.text.size() == 6 && p.text.compare(0, 3, "<0x") == 0 && p.text[5] == '>') {
        const int v = std::stoi(p.text.substr(3, 2), nullptr, 16);
        if (v >= 0 && v < 256) byte_ids_[v] = static_cast<int>(i);
      }
    }
    if (byte_fallback_)
      for (int b : byte_ids_)
        if (b < 0) throw std::runtime_error("tokenizer: byte fallback is on but a byte piece is missing");
    if (unk_id_ < 0) throw std::runtime_error("tokenizer: the model has no <unk>");
    std::sort(keys.begin(), keys.end());
    std::vector<const char*> k(keys.size());
    std::vector<size_t> len(keys.size());
    std::vector<int> val(keys.size());
    for (size_t i = 0; i < keys.size(); ++i) {
      k[i] = keys[i].first.c_str();
      len[i] = keys[i].first.size();
      val[i] = keys[i].second;
    }
    if (piece_trie_.build(k.size(), const_cast<char**>(k.data()), len.data(), val.data()) != 0)
      throw std::runtime_error("tokenizer: cannot build the piece trie");
  }

  // Model::EncodeOptimized of the unigram model
  std::vector<int> encode_normalized(const std::string& normalized) const {
    std::vector<int> ids;
    if (normalized.empty()) return ids;
    struct Node {
      int id = -1;
      float score = 0;
      int starts_at = -1;
    };
    const size_t size = normalized.size();
    const float unk_score = min_score_ - 10.0f;  // kUnkPenalty
    std::vector<Node> best(size + 1);
    size_t starts_at = 0, max_frontier = 0;
    constexpr float kReset = 100000.0f;
    while (starts_at < size) {
      size_t node_pos = 0, key_pos = starts_at;
      float score_here = best[starts_at].score;
      if (score_here < -kReset || score_here > kReset) {
        const float offset = score_here;
        for (size_t i = starts_at; i <= max_frontier; ++i)
          if (i == starts_at || best[i].starts_at != -1) best[i].score -= offset;
        score_here = 0.0f;
      }
      bool has_single = false;
      const int mblen = static_cast<int>(std::min<size_t>(one_char_len(normalized.data() + starts_at), size - starts_at));
      while (key_pos < size) {
        const int ret = piece_trie_.traverse(normalized.data(), node_pos, key_pos, key_pos + 1);
        if (ret == -2) break;
        if (ret >= 0 && ret < static_cast<int>(pieces_.size())) {
          const Piece& pc = pieces_[ret];
          if (pc.type == 5) continue;  // unused
          max_frontier = std::max(max_frontier, key_pos);
          auto& target = best[key_pos];
          const size_t length = key_pos - starts_at;
          const float s = pc.type == 4 ? 0.1f * (static_cast<float>(length) - 1.0f) : pc.score;
          const float cand = s + score_here;
          if (target.starts_at == -1 || cand > target.score) {
            target.score = cand;
            target.starts_at = static_cast<int>(starts_at);
            target.id = ret;
          }
          if (!has_single && length == static_cast<size_t>(mblen)) has_single = true;
        }
      }
      if (!has_single) {
        max_frontier = std::max(max_frontier, starts_at + static_cast<size_t>(mblen));
        auto& target = best[starts_at + mblen];
        const float cand = unk_score + score_here;
        if (target.starts_at == -1 || cand > target.score) {
          target.score = cand;
          target.starts_at = static_cast<int>(starts_at);
          target.id = unk_id_;
        }
      }
      starts_at += mblen;
    }
    // backtrack; with byte fallback an unknown character becomes the byte pieces of its UTF-8 bytes (SentencePieceProcessor)
    std::vector<std::pair<int, std::pair<int, int>>> path;  // id, [start, end)
    int ends_at = static_cast<int>(size);
    while (ends_at > 0) {
      const auto& n = best[ends_at];
      path.push_back({n.id, {n.starts_at, ends_at}});
      ends_at = n.starts_at;
    }
    std::reverse(path.begin(), path.end());
    for (const auto& [id, range] : path) {
      if (id == unk_id_ && byte_fallback_) {
        for (int k = range.first; k < range.second; ++k) ids.push_back(byte_ids_[static_cast<unsigned char>(normalized[k])]);
      } else {
        ids.push_back(id);
      }
    }
    return ids;
  }
};

// ---- prompt_clean of tt_dit (ftfy.fix_text, two html.unescape, strip; whitespace_clean), the supported subset ---------------------------------
inline void append_utf8(std::string& out, uint32_t cp) {
  if (cp < 0x80) out += static_cast<char>(cp);
  else if (cp < 0x800) { out += static_cast<char>(0xC0 | (cp >> 6)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
  else if (cp < 0x10000) { out += static_cast<char>(0xE0 | (cp >> 12)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
  else { out += static_cast<char>(0xF0 | (cp >> 18)); out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F)); out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F)); out += static_cast<char>(0x80 | (cp & 0x3F)); }
}

inline std::vector<uint32_t> decode_utf8(const std::string& s) {
  std::vector<uint32_t> out;
  for (size_t i = 0; i < s.size();) {
    const unsigned char c = static_cast<unsigned char>(s[i]);
    size_t len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
    if (len == 0 || i + len > s.size()) throw std::runtime_error("prompt_clean: invalid UTF-8");
    uint32_t cp = len == 1 ? c : (c & (0xFF >> (len + 1)));
    for (size_t k = 1; k < len; ++k) cp = (cp << 6) | (static_cast<unsigned char>(s[i + k]) & 0x3F);
    out.push_back(cp);
    i += len;
  }
  return out;
}

inline std::string html_unescape_once(const std::string& s) {
  static const std::map<std::string, uint32_t> names = {{"amp", '&'}, {"lt", '<'}, {"gt", '>'}, {"quot", '"'}, {"apos", '\''}, {"nbsp", 0xA0},
                                                        {"copy", 0xA9}, {"reg", 0xAE}, {"hellip", 0x2026}, {"mdash", 0x2014}, {"ndash", 0x2013}};
  std::string out;
  for (size_t i = 0; i < s.size();) {
    if (s[i] != '&') { out += s[i++]; continue; }
    const size_t semi = s.find(';', i + 1);
    if (semi == std::string::npos || semi - i > 12) { out += s[i++]; continue; }
    const std::string name = s.substr(i + 1, semi - i - 1);
    uint32_t cp = 0;
    bool ok = false;
    if (!name.empty() && name[0] == '#') {
      try {
        cp = (name.size() > 1 && (name[1] == 'x' || name[1] == 'X')) ? static_cast<uint32_t>(std::stoul(name.substr(2), nullptr, 16))
                                                                   : static_cast<uint32_t>(std::stoul(name.substr(1)));
        ok = cp != 0 && cp < 0x110000;
      } catch (...) {}
    } else if (auto it = names.find(name); it != names.end()) {
      cp = it->second;
      ok = true;
    }
    if (ok) { append_utf8(out, cp); i = semi + 1; } else { out += s[i++]; }
  }
  return out;
}

// the Python \s of re (Unicode): ASCII whitespace plus the Unicode spaces
inline bool is_space_cp(uint32_t c) {
  return c == ' ' || (c >= 9 && c <= 13) || (c >= 0x1c && c <= 0x1f) || c == 0x85 || c == 0xA0 || c == 0x1680 || (c >= 0x2000 && c <= 0x200a) ||
         c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f || c == 0x3000;
}

inline std::string prompt_clean(const std::string& text) {
  // ftfy.fix_text, the supported part: fullwidth ASCII, curly quotes, Latin ligatures
  std::string fixed;
  for (uint32_t cp : decode_utf8(text)) {
    if (cp >= 0xFF01 && cp <= 0xFF5E) { fixed += static_cast<char>(cp - 0xFF01 + 0x21); continue; }
    if (cp == 0x3000) { fixed += ' '; continue; }
    switch (cp) {
      case 0x2018: case 0x2019: case 0x201A: case 0x201B: fixed += '\''; continue;
      case 0x201C: case 0x201D: case 0x201E: case 0x201F: fixed += '"'; continue;
      case 0xFB00: fixed += "ff"; continue;
      case 0xFB01: fixed += "fi"; continue;
      case 0xFB02: fixed += "fl"; continue;
      case 0xFB03: fixed += "ffi"; continue;
      case 0xFB04: fixed += "ffl"; continue;
      default: append_utf8(fixed, cp);
    }
  }
  std::string t = html_unescape_once(html_unescape_once(fixed));
  // basic_clean strips; whitespace_clean collapses every run of whitespace to one space and strips
  std::string out;
  bool pending_space = false;
  for (uint32_t cp : decode_utf8(t)) {
    if (is_space_cp(cp)) { pending_space = !out.empty(); continue; }
    if (pending_space) { out += ' '; pending_space = false; }
    append_utf8(out, cp);
  }
  return out;
}

}  // namespace wantok
