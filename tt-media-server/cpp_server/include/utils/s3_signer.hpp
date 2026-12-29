// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <chrono>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

/**
 * AWS Signature Version 4 for S3, signed locally: a request's Authorization
 * header and a presigned GET URL. No network.
 * https://docs.aws.amazon.com/AmazonS3/latest/API/sig-v4-authenticating-requests.html
 */
namespace tt::utils::s3 {

/** SigV4 presigned URLs live at most 7 days. */
inline constexpr int64_t K_MAX_PRESIGN_SECONDS = 7 * 24 * 3600;

/** Body hash of a presigned GET: the client sends the body, not the signer. */
inline constexpr const char* K_UNSIGNED_PAYLOAD = "UNSIGNED-PAYLOAD";

struct Credentials {
  std::string accessKeyId;
  std::string secretAccessKey;
  std::string sessionToken;  // empty for a long-term key
};

/** One request to sign. */
struct Request {
  std::string method;  // "GET", "PUT"
  std::string host;    // the Host header: "bucket.s3.amazonaws.com", "h:9000"
  std::string path;    // already URI-encoded, see encodeKeyPath()
  std::vector<std::pair<std::string, std::string>> query;  // not encoded
  std::map<std::string, std::string> headers;  // lower-case names, not host
  std::string payloadHash;  // sha256Hex(body) or K_UNSIGNED_PAYLOAD
};

std::string sha256Hex(std::string_view data);

/** RFC 3986 encoding as SigV4 wants it: only A-Z a-z 0-9 - _ . ~ stay as they
 *  are; `/` stays too when `keepSlash` (an object key in a path). */
std::string uriEncode(std::string_view value, bool keepSlash);

/** "/" + the URI-encoded key, keeping its slashes. */
std::string encodeKeyPath(std::string_view key);

/** 20130524T000000Z */
std::string amzDate(std::chrono::system_clock::time_point when);

/** The `Authorization` header value. `amzDateValue` must equal the request's
 *  `x-amz-date` header (or the `Date` it signs). */
std::string authorization(const Request& request,
                          const Credentials& credentials,
                          const std::string& region,
                          const std::string& amzDateValue);

/** The query string of a presigned GET (without `?`): X-Amz-* and the
 *  signature. `request.query` must not hold X-Amz-* keys. */
std::string presignedQuery(const Request& request,
                           const Credentials& credentials,
                           const std::string& region,
                           const std::string& amzDateValue,
                           int64_t expiresSeconds);

}  // namespace tt::utils::s3
