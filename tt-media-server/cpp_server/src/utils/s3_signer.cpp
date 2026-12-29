// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/s3_signer.hpp"

#include <openssl/evp.h>
#include <openssl/hmac.h>

#include <algorithm>
#include <ctime>
#include <stdexcept>

namespace tt::utils::s3 {

namespace {

constexpr const char* K_ALGORITHM = "AWS4-HMAC-SHA256";

std::string hex(const unsigned char* data, size_t size) {
  static constexpr char kDigits[] = "0123456789abcdef";
  std::string out;
  out.reserve(size * 2);
  for (size_t i = 0; i < size; ++i) {
    out.push_back(kDigits[data[i] >> 4]);
    out.push_back(kDigits[data[i] & 0x0f]);
  }
  return out;
}

std::string hmacSha256(std::string_view key, std::string_view data) {
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned int size = 0;
  if (HMAC(EVP_sha256(), key.data(), static_cast<int>(key.size()),
           reinterpret_cast<const unsigned char*>(data.data()), data.size(),
           digest, &size) == nullptr) {
    throw std::runtime_error("HMAC-SHA256 failed");
  }
  return std::string(reinterpret_cast<const char*>(digest), size);
}

/** Leading and trailing spaces dropped, inner runs of spaces made one. */
std::string canonicalHeaderValue(std::string_view value) {
  std::string out;
  bool space = false;
  for (char c : value) {
    if (c == ' ' || c == '\t') {
      space = !out.empty();
      continue;
    }
    if (space) out.push_back(' ');
    space = false;
    out.push_back(c);
  }
  return out;
}

std::string canonicalQuery(
    const std::vector<std::pair<std::string, std::string>>& query) {
  std::vector<std::pair<std::string, std::string>> encoded;
  encoded.reserve(query.size());
  for (const auto& [key, value] : query) {
    encoded.emplace_back(uriEncode(key, false), uriEncode(value, false));
  }
  std::sort(encoded.begin(), encoded.end());
  std::string out;
  for (const auto& [key, value] : encoded) {
    if (!out.empty()) out.push_back('&');
    out += key + "=" + value;
  }
  return out;
}

std::map<std::string, std::string> allHeaders(const Request& request) {
  auto headers = request.headers;
  headers["host"] = request.host;
  return headers;
}

std::string signedHeaderNames(const std::map<std::string, std::string>& h) {
  std::string out;
  for (const auto& [name, value] : h) {
    if (!out.empty()) out.push_back(';');
    out += name;
  }
  return out;
}

std::string scope(const std::string& amzDateValue, const std::string& region) {
  return amzDateValue.substr(0, 8) + "/" + region + "/s3/aws4_request";
}

/** The hex signature of a request whose query already holds every X-Amz-*
 *  key a presigned URL needs. */
std::string signature(const Request& request, const Credentials& credentials,
                      const std::string& region,
                      const std::string& amzDateValue) {
  if (amzDateValue.size() != 16) {
    throw std::invalid_argument("amz date must look like 20130524T000000Z");
  }
  const auto headers = allHeaders(request);
  std::string canonical = request.method + "\n" + request.path + "\n" +
                          canonicalQuery(request.query) + "\n";
  for (const auto& [name, value] : headers) {
    canonical += name + ":" + canonicalHeaderValue(value) + "\n";
  }
  canonical += "\n" + signedHeaderNames(headers) + "\n" + request.payloadHash;

  const std::string stringToSign =
      std::string(K_ALGORITHM) + "\n" + amzDateValue + "\n" +
      scope(amzDateValue, region) + "\n" + sha256Hex(canonical);
  std::string key = hmacSha256("AWS4" + credentials.secretAccessKey,
                               amzDateValue.substr(0, 8));
  key = hmacSha256(key, region);
  key = hmacSha256(key, "s3");
  key = hmacSha256(key, "aws4_request");
  const std::string raw = hmacSha256(key, stringToSign);
  return hex(reinterpret_cast<const unsigned char*>(raw.data()), raw.size());
}

}  // namespace

std::string sha256Hex(std::string_view data) {
  unsigned char digest[EVP_MAX_MD_SIZE];
  unsigned int size = 0;
  if (EVP_Digest(data.data(), data.size(), digest, &size, EVP_sha256(),
                 nullptr) != 1) {
    throw std::runtime_error("SHA-256 failed");
  }
  return hex(digest, size);
}

std::string uriEncode(std::string_view value, bool keepSlash) {
  static constexpr char kDigits[] = "0123456789ABCDEF";
  std::string out;
  out.reserve(value.size() * 3);
  for (char ch : value) {
    const auto c = static_cast<unsigned char>(ch);
    const bool unreserved = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') ||
                            (c >= '0' && c <= '9') || c == '-' || c == '_' ||
                            c == '.' || c == '~' || (keepSlash && c == '/');
    if (unreserved) {
      out.push_back(static_cast<char>(c));
    } else {
      out.push_back('%');
      out.push_back(kDigits[c >> 4]);
      out.push_back(kDigits[c & 0x0f]);
    }
  }
  return out;
}

std::string encodeKeyPath(std::string_view key) {
  return "/" + uriEncode(key, true);
}

std::string amzDate(std::chrono::system_clock::time_point when) {
  const std::time_t seconds = std::chrono::system_clock::to_time_t(when);
  std::tm utc{};
  gmtime_r(&seconds, &utc);
  char buffer[17];
  std::strftime(buffer, sizeof(buffer), "%Y%m%dT%H%M%SZ", &utc);
  return buffer;
}

std::string authorization(const Request& request,
                          const Credentials& credentials,
                          const std::string& region,
                          const std::string& amzDateValue) {
  return std::string(K_ALGORITHM) + " Credential=" + credentials.accessKeyId +
         "/" + scope(amzDateValue, region) +
         ",SignedHeaders=" + signedHeaderNames(allHeaders(request)) +
         ",Signature=" + signature(request, credentials, region, amzDateValue);
}

std::string presignedQuery(const Request& request,
                           const Credentials& credentials,
                           const std::string& region,
                           const std::string& amzDateValue,
                           int64_t expiresSeconds) {
  Request signedRequest = request;
  auto& query = signedRequest.query;
  query.emplace_back("X-Amz-Algorithm", K_ALGORITHM);
  query.emplace_back("X-Amz-Credential", credentials.accessKeyId + "/" +
                                             scope(amzDateValue, region));
  query.emplace_back("X-Amz-Date", amzDateValue);
  query.emplace_back("X-Amz-Expires", std::to_string(expiresSeconds));
  query.emplace_back("X-Amz-SignedHeaders",
                     signedHeaderNames(allHeaders(request)));
  if (!credentials.sessionToken.empty()) {
    query.emplace_back("X-Amz-Security-Token", credentials.sessionToken);
  }
  const std::string sig =
      signature(signedRequest, credentials, region, amzDateValue);
  return canonicalQuery(query) + "&X-Amz-Signature=" + sig;
}

}  // namespace tt::utils::s3
