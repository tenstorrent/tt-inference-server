// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <arpa/inet.h>

#include <cctype>
#include <cstdlib>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>

/**
 * Which media URLs a request may carry, and how they are checked. The same
 * policy as the Python server's `utils/media_downloader.py` (allowed-domains
 * mode), so a deployment is configured once and answers the same way:
 *
 *  - only `http` and `https`;
 *  - the host must be on the operator's allowed list (`MEDIA_URL_ALLOWED_DOMAINS`:
 *    exact host names, or `*.suffix` wildcards that match any subdomain of the
 *    suffix, never the bare suffix and never `evil-suffix`). With an empty list
 *    every URL is refused, so the download surface exists only where an
 *    operator opened it;
 *  - a URL is at most `MEDIA_URL_MAX_LENGTH` characters (4096), a presigned
 *    URL included;
 *  - the check runs on the first URL and on every redirect hop;
 *  - the answer's `Content-Type` must fit what the field holds (an image, a
 *    video or an audio), so an HTML error or login page is not read as media;
 *  - errors and logs never carry the query string (presigned URLs keep their
 *    credentials there).
 *
 * Not in this server: Python's `media_url_allow_public_hosts` (any public
 * host, with the connection pinned to the checked address). The HTTP client
 * here cannot pin an address, so only the allowed list is supported.
 *
 * Header only and free of network code, so it is unit-tested on its own.
 */
namespace tt::utils::media_url {

/** What went wrong with a media URL; the HTTP status is Python's. */
enum class ErrorKind {
  Policy,    // 400: the URL violates the policy (scheme, domain, redirects)
  TooLarge,  // 413: the body is over the byte cap
  Fetch,     // 422: the origin failed us (HTTP error, network, deadline)
  Config,    // 500: the server is misconfigured (not the client's fault)
};

class MediaUrlError : public std::runtime_error {
 public:
  MediaUrlError(ErrorKind kind, const std::string& message)
      : std::runtime_error(message), kind_(kind) {}
  ErrorKind kind() const { return kind_; }
  int status() const {
    switch (kind_) {
      case ErrorKind::Policy: return 400;
      case ErrorKind::TooLarge: return 413;
      case ErrorKind::Fetch: return 422;
      case ErrorKind::Config: return 500;
    }
    return 500;
  }

 private:
  ErrorKind kind_;
};

struct Config {
  bool enabled = true;                // MEDIA_URL_DOWNLOAD_ENABLED
  std::string allowedDomains;         // MEDIA_URL_ALLOWED_DOMAINS, comma separated
  bool allowPublicHosts = false;      // MEDIA_URL_ALLOW_PUBLIC_HOSTS (not supported)
  size_t maxBytes = 50'000'000;       // MEDIA_URL_MAX_BYTES
  double timeoutSeconds = 300.0;      // MEDIA_URL_TIMEOUT_SECONDS, all URLs of one request
  int maxRedirects = 5;               // MEDIA_URL_MAX_REDIRECTS
  size_t maxUrlLength = 4096;         // MEDIA_URL_MAX_LENGTH

  static Config fromEnv() {
    Config c;
    auto text = [](const char* name) -> std::optional<std::string> {
      const char* v = std::getenv(name);
      if (v == nullptr || *v == '\0') return std::nullopt;
      return std::string(v);
    };
    auto flag = [](const std::string& v) {
      std::string l;
      for (char ch : v) l += static_cast<char>(std::tolower(ch));
      return !(l == "0" || l == "false" || l == "no" || l == "off");
    };
    if (auto v = text("MEDIA_URL_DOWNLOAD_ENABLED")) c.enabled = flag(*v);
    if (auto v = text("MEDIA_URL_ALLOWED_DOMAINS")) c.allowedDomains = *v;
    if (auto v = text("MEDIA_URL_ALLOW_PUBLIC_HOSTS")) {
      c.allowPublicHosts = flag(*v);
    }
    try {
      if (auto v = text("MEDIA_URL_MAX_BYTES")) c.maxBytes = std::stoull(*v);
      if (auto v = text("MEDIA_URL_TIMEOUT_SECONDS")) {
        c.timeoutSeconds = std::stod(*v);
      }
      if (auto v = text("MEDIA_URL_MAX_REDIRECTS")) c.maxRedirects = std::stoi(*v);
      if (auto v = text("MEDIA_URL_MAX_LENGTH")) c.maxUrlLength = std::stoull(*v);
    } catch (const std::exception&) {
      throw MediaUrlError(ErrorKind::Config,
                          "MEDIA_URL_MAX_BYTES, MEDIA_URL_TIMEOUT_SECONDS, "
                          "MEDIA_URL_MAX_REDIRECTS and MEDIA_URL_MAX_LENGTH "
                          "must be numbers");
    }
    return c;
  }
};

/** Python `redact_url`: no user info, no query string, no fragment. */
inline std::string redactUrl(const std::string& url) {
  std::string stripped = url.substr(0, url.find('#'));
  stripped = stripped.substr(0, stripped.find('?'));
  const auto sep = stripped.find("://");
  if (sep == std::string::npos) return stripped;
  const std::string scheme = stripped.substr(0, sep + 3);
  const std::string rest = stripped.substr(sep + 3);
  const auto slash = rest.find('/');
  std::string authority = rest.substr(0, slash);
  const std::string path =
      slash == std::string::npos ? std::string() : rest.substr(slash);
  const auto at = authority.rfind('@');
  if (at != std::string::npos) authority = authority.substr(at + 1);
  return scheme + authority + path;
}

struct ParsedUrl {
  std::string scheme;     // "http" or "https"
  std::string host;       // as written (brackets removed for IPv6)
  int port = 0;           // 0: the scheme's default
  std::string target;     // path and query, "/" when empty
  /** `host[:port]` for the Host header and the client address. */
  std::string authority() const {
    const bool v6 = host.find(':') != std::string::npos;
    std::string out = v6 ? "[" + host + "]" : host;
    if (port != 0) out += ":" + std::to_string(port);
    return out;
  }
};

namespace detail {

inline std::string lower(std::string s) {
  for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  return s;
}

/** The host in canonical form: an IP literal as `inet_ntop` prints it, a name
 *  lowercased and without a trailing dot. Non-ASCII names are refused (send
 *  the punycode form). */
inline std::string normalizeHostname(std::string host) {
  while (!host.empty() && host.back() == '.') host.pop_back();
  if (host.size() >= 2 && host.front() == '[' && host.back() == ']') {
    host = host.substr(1, host.size() - 2);
  }
  unsigned char buf[sizeof(struct in6_addr)];
  char text[INET6_ADDRSTRLEN];
  if (inet_pton(AF_INET, host.c_str(), buf) == 1) {
    inet_ntop(AF_INET, buf, text, sizeof(text));
    return text;
  }
  if (inet_pton(AF_INET6, host.c_str(), buf) == 1) {
    inet_ntop(AF_INET6, buf, text, sizeof(text));
    return text;
  }
  if (host.empty()) {
    throw MediaUrlError(ErrorKind::Policy, "Invalid hostname ''");
  }
  for (char ch : host) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (!(std::isalnum(c) || ch == '-' || ch == '.' || ch == '_')) {
      throw MediaUrlError(ErrorKind::Policy,
                          "Invalid hostname '" + host + "'");
    }
  }
  return lower(host);
}

inline bool hasUnsafeChars(const std::string& url) {
  for (char ch : url) {
    const unsigned char c = static_cast<unsigned char>(ch);
    if (c <= 0x20 || c == 0x7f || ch == '\\') return true;
  }
  return false;
}

}  // namespace detail

/** Splits an http(s) URL. Throws Policy for anything else, for user info
 *  (`user:pass@host`), for a bad port and for an empty host. */
inline ParsedUrl parseUrl(const std::string& url) {
  const std::string safe = redactUrl(url);
  ParsedUrl out;
  const std::string head = detail::lower(url.substr(0, 8));
  size_t start = 0;
  if (head.rfind("https://", 0) == 0) {
    out.scheme = "https";
    start = 8;
  } else if (head.rfind("http://", 0) == 0) {
    out.scheme = "http";
    start = 7;
  } else {
    throw MediaUrlError(ErrorKind::Policy,
                        "Media URL must be http(s) with a hostname, got: '" +
                            safe + "'");
  }
  if (detail::hasUnsafeChars(url)) {
    throw MediaUrlError(ErrorKind::Policy,
                        "Invalid media URL: '" + safe + "'");
  }
  const std::string rest = url.substr(start);
  const auto end = rest.find_first_of("/?#");
  const std::string authority = rest.substr(0, end);
  std::string tail = end == std::string::npos ? std::string() : rest.substr(end);
  if (authority.find('@') != std::string::npos) {
    throw MediaUrlError(ErrorKind::Policy,
                        "Media URL must not carry credentials: '" + safe + "'");
  }
  std::string hostPart = authority;
  if (!authority.empty() && authority.front() == '[') {
    const auto close = authority.find(']');
    if (close == std::string::npos) {
      throw MediaUrlError(ErrorKind::Policy,
                          "Invalid media URL: '" + safe + "'");
    }
    hostPart = authority.substr(1, close - 1);
    const std::string after = authority.substr(close + 1);
    if (!after.empty()) {
      if (after[0] != ':') {
        throw MediaUrlError(ErrorKind::Policy,
                            "Invalid media URL: '" + safe + "'");
      }
      out.port = -1;
      try {
        out.port = std::stoi(after.substr(1));
      } catch (const std::exception&) {
      }
    }
  } else {
    const auto colon = authority.rfind(':');
    if (colon != std::string::npos) {
      hostPart = authority.substr(0, colon);
      out.port = -1;
      const std::string digits = authority.substr(colon + 1);
      if (!digits.empty() &&
          digits.find_first_not_of("0123456789") == std::string::npos &&
          digits.size() <= 5) {
        out.port = std::stoi(digits);
      }
    }
  }
  if (out.port < 0 || out.port > 65535) {
    throw MediaUrlError(ErrorKind::Policy,
                        "Invalid port in media URL: '" + safe + "'");
  }
  if (hostPart.empty()) {
    throw MediaUrlError(ErrorKind::Policy,
                        "Media URL must be http(s) with a hostname, got: '" +
                            safe + "'");
  }
  out.host = hostPart;
  // The fragment is never sent.
  const auto hash = tail.find('#');
  if (hash != std::string::npos) tail = tail.substr(0, hash);
  if (tail.empty() || tail[0] == '?') tail = "/" + tail;
  out.target = tail;
  return out;
}

struct AllowedDomains {
  std::set<std::string> exact;
  std::set<std::string> suffixes;
};

/** Python `_allowed_domains`: `a.example.com` is exact, `*.example.com` is a
 *  label-anchored suffix. A bare `*` is refused: "allow everything" must not be
 *  expressible. A bad entry is the operator's error (Config, 500). */
inline AllowedDomains parseAllowedDomains(const std::string& raw) {
  AllowedDomains out;
  size_t pos = 0;
  while (pos <= raw.size()) {
    const auto comma = raw.find(',', pos);
    std::string entry = raw.substr(
        pos, comma == std::string::npos ? std::string::npos : comma - pos);
    pos = comma == std::string::npos ? raw.size() + 1 : comma + 1;
    const auto a = entry.find_first_not_of(" \t");
    if (a == std::string::npos) continue;
    entry = entry.substr(a, entry.find_last_not_of(" \t") - a + 1);
    try {
      if (entry == "*" || entry == "*.") {
        throw MediaUrlError(ErrorKind::Policy, "bare '*' entries are not allowed");
      }
      if (entry.rfind("*.", 0) == 0) {
        out.suffixes.insert(detail::normalizeHostname(entry.substr(2)));
      } else {
        out.exact.insert(detail::normalizeHostname(entry));
      }
    } catch (const MediaUrlError& e) {
      throw MediaUrlError(ErrorKind::Config,
                          std::string("Misconfigured MEDIA_URL_ALLOWED_DOMAINS: ") +
                              e.what());
    }
  }
  return out;
}

inline bool hostIsAllowed(const std::string& host, const AllowedDomains& allowed) {
  if (allowed.exact.count(host) > 0) return true;
  for (const auto& suffix : allowed.suffixes) {
    const std::string dotted = "." + suffix;
    if (host.size() > dotted.size() &&
        host.compare(host.size() - dotted.size(), dotted.size(), dotted) == 0) {
      return true;
    }
  }
  return false;
}

/** Python `check_media_url_policy`: the parsed URL, or a MediaUrlError. The
 *  messages are Python's (with this server's variable names). */
inline ParsedUrl checkPolicy(const std::string& url, const Config& config) {
  if (!config.enabled) {
    throw MediaUrlError(ErrorKind::Policy,
                        "Media URL download is disabled on this server "
                        "(MEDIA_URL_DOWNLOAD_ENABLED=0); send the asset inline.");
  }
  const AllowedDomains allowed = parseAllowedDomains(config.allowedDomains);
  if (allowed.exact.empty() && allowed.suffixes.empty()) {
    throw MediaUrlError(ErrorKind::Policy,
                        "Media URL download requires MEDIA_URL_ALLOWED_DOMAINS "
                        "to be configured on this server; send the asset inline.");
  }
  if (url.size() > config.maxUrlLength) {
    // Not echoed: the URL may carry a credential in its query.
    throw MediaUrlError(ErrorKind::Policy,
                        "Media URL is " + std::to_string(url.size()) +
                            " characters, over the " +
                            std::to_string(config.maxUrlLength) +
                            "-character limit");
  }
  ParsedUrl parsed = parseUrl(url);
  const std::string host = detail::normalizeHostname(parsed.host);
  if (!hostIsAllowed(host, allowed)) {
    // The list itself is deployment configuration: not echoed.
    throw MediaUrlError(ErrorKind::Policy,
                        "Media URL domain '" + host +
                            "' is not in the allowed domains list");
  }
  parsed.host = host;
  return parsed;
}

/** What the media type of an answer says about the file. `kind` is what the
 *  field holds: "image", "video" or "audio". Accepted: `<kind>/*` and the
 *  generic binary types a bucket sends for an upload made without a type
 *  (`application/octet-stream`, `binary/octet-stream`), and no header at all.
 *  Refused: anything else (`text/html` of an error or login page, JSON, ...).
 *  The content is decoded later anyway; this only gives a clear message and
 *  stops a wrong answer early. Throws Fetch (422), as Python does for an
 *  origin that fails us. */
inline void checkContentType(const std::string& header, const std::string& kind,
                             const std::string& safeUrl) {
  std::string type = header.substr(0, header.find(';'));
  const auto a = type.find_first_not_of(" \t");
  if (a == std::string::npos) return;  // no Content-Type
  type = detail::lower(type.substr(a, type.find_last_not_of(" \t") - a + 1));
  if (type == "application/octet-stream" || type == "binary/octet-stream") return;
  if (type.rfind(kind + "/", 0) == 0) return;
  throw MediaUrlError(ErrorKind::Fetch,
                      "Media URL returned content type '" + type +
                          "', expected " + (kind == "image" ? "an " : "a ") +
                          kind + ": " + safeUrl);
}

/** The URL a redirect `Location` points to, from the URL that answered. */
inline std::string joinRedirect(const ParsedUrl& base, const std::string& location) {
  const std::string head = detail::lower(location.substr(0, 8));
  if (head.rfind("http://", 0) == 0 || head.rfind("https://", 0) == 0) {
    return location;
  }
  if (location.rfind("//", 0) == 0) return base.scheme + ":" + location;
  const std::string origin = base.scheme + "://" + base.authority();
  if (!location.empty() && location[0] == '/') return origin + location;
  // A relative path: next to the current document, query dropped.
  std::string dir = base.target.substr(0, base.target.find('?'));
  dir = dir.substr(0, dir.rfind('/') + 1);
  return origin + dir + location;
}

}  // namespace tt::utils::media_url
