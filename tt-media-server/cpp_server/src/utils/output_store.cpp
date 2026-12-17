// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/output_store.hpp"

#include <drogon/HttpClient.h>
#include <trantor/net/EventLoopThread.h>

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <future>
#include <iterator>
#include <sstream>
#include <thread>

#include "utils/logger.hpp"

namespace tt::utils {

namespace {

std::string env(const char* name) {
  const char* value = std::getenv(name);
  return value == nullptr ? std::string() : std::string(value);
}

std::string firstEnv(std::initializer_list<const char*> names) {
  for (const char* name : names) {
    if (auto value = env(name); !value.empty()) return value;
  }
  return {};
}

int64_t envInteger(const char* name, int64_t fallback) {
  const std::string value = env(name);
  if (value.empty()) return fallback;
  char* end = nullptr;
  const long long parsed = std::strtoll(value.c_str(), &end, 10);
  if (end == value.c_str() || *end != '\0') {
    throw OutputStoreConfigError(std::string(name) +
                                 " must be an integer, not '" + value + "'");
  }
  return parsed;
}

std::string trimSlashes(std::string value) {
  const auto first = value.find_first_not_of('/');
  if (first == std::string::npos) return {};
  const auto last = value.find_last_not_of('/');
  return value.substr(first, last - first + 1);
}

/** A bucket name that can be the first label of a host name. A dotted name is
 *  not: it would not match the store's TLS certificate. */
bool hostableBucket(const std::string& bucket) {
  if (bucket.size() < 3 || bucket.size() > 63) return false;
  for (char c : bucket) {
    if (!(std::islower(static_cast<unsigned char>(c)) ||
          std::isdigit(static_cast<unsigned char>(c)) || c == '-')) {
      return false;
    }
  }
  return bucket.front() != '-' && bucket.back() != '-';
}

/** An IP address or localhost: no DNS name to put the bucket in front of. */
bool isAddressHost(const std::string& authority) {
  std::string host = authority;
  if (!host.empty() && host.front() == '[') return true;  // IPv6
  host = host.substr(0, host.find(':'));
  if (host == "localhost") return true;
  return !host.empty() &&
         host.find_first_not_of("0123456789.") == std::string::npos;
}

trantor::EventLoop* uploadLoop() {
  static trantor::EventLoopThread thread("OutputStoreLoop");
  static const bool started = [] {
    thread.run();
    return true;
  }();
  (void)started;
  return thread.getLoop();
}

/** The `<Code>` of an S3 XML error body, else the start of the body. */
std::string errorCode(const std::string& body) {
  const auto open = body.find("<Code>");
  const auto close = body.find("</Code>");
  if (open != std::string::npos && close != std::string::npos && close > open) {
    return body.substr(open + 6, close - open - 6);
  }
  return body.substr(0, 200);
}

bool retryable(int status) {
  return status == 408 || status == 429 || status >= 500;
}

}  // namespace

OutputStoreSettings OutputStoreSettings::fromEnv() {
  OutputStoreSettings s;
  s.bucket = env("S3_BUCKET");
  if (const char* prefix = std::getenv("S3_PREFIX")) s.prefix = prefix;
  s.endpointUrl = env("S3_ENDPOINT_URL");
  s.region = firstEnv({"S3_REGION", "AWS_REGION", "AWS_DEFAULT_REGION"});
  if (s.region.empty()) s.region = "us-east-1";
  if (auto style = env("S3_ADDRESSING_STYLE"); !style.empty()) {
    s.addressingStyle = style;
  }
  s.urlExpirySeconds = envInteger("S3_URL_EXPIRY_SECONDS", s.urlExpirySeconds);
  s.maxAttempts =
      static_cast<int>(envInteger("S3_MAX_ATTEMPTS", s.maxAttempts));
  s.credentials.accessKeyId = env("AWS_ACCESS_KEY_ID");
  s.credentials.secretAccessKey = env("AWS_SECRET_ACCESS_KEY");
  s.credentials.sessionToken = env("AWS_SESSION_TOKEN");
  return s;
}

void OutputStoreSettings::check() const {
  if (bucket.empty()) {
    throw OutputStoreConfigError("OUTPUT_STORE is s3 but S3_BUCKET is not set");
  }
  if (urlExpirySeconds < 1 || urlExpirySeconds > s3::K_MAX_PRESIGN_SECONDS) {
    throw OutputStoreConfigError("S3_URL_EXPIRY_SECONDS must be 1 to " +
                                 std::to_string(s3::K_MAX_PRESIGN_SECONDS) +
                                 ", not " + std::to_string(urlExpirySeconds));
  }
  if (maxAttempts < 1) {
    throw OutputStoreConfigError("S3_MAX_ATTEMPTS must be at least 1");
  }
  if (addressingStyle != "auto" && addressingStyle != "path" &&
      addressingStyle != "virtual") {
    throw OutputStoreConfigError(
        "S3_ADDRESSING_STYLE must be auto, path or virtual, not '" +
        addressingStyle + "'");
  }
  if (!endpointUrl.empty() && endpointUrl.rfind("http://", 0) != 0 &&
      endpointUrl.rfind("https://", 0) != 0) {
    throw OutputStoreConfigError(
        "S3_ENDPOINT_URL must start with http:// or https://");
  }
  // The C++ server signs with a static key only: no instance profile or
  // credentials file, so a missing key fails here and not on the first job.
  if (credentials.accessKeyId.empty() || credentials.secretAccessKey.empty()) {
    throw OutputStoreConfigError(
        "OUTPUT_STORE is s3 but AWS_ACCESS_KEY_ID or AWS_SECRET_ACCESS_KEY is "
        "not set");
  }
}

OutputStore::OutputStore(OutputStoreSettings settings)
    : settings_(std::move(settings)) {
  settings_.check();
}

std::unique_ptr<OutputStore> OutputStore::fromEnv() {
  const std::string mode = env("OUTPUT_STORE");
  if (mode.empty() || mode == "local") return nullptr;
  if (mode != "s3") {
    throw OutputStoreConfigError("OUTPUT_STORE must be local or s3, not '" +
                                 mode + "'");
  }
  return std::make_unique<OutputStore>(OutputStoreSettings::fromEnv());
}

std::string OutputStore::objectKey(const std::string& jobId,
                                   const std::string& fileName) const {
  const std::string prefix = trimSlashes(settings_.prefix);
  return prefix.empty() ? jobId + "/" + fileName
                        : prefix + "/" + jobId + "/" + fileName;
}

ObjectLocation OutputStore::locate(const std::string& key) const {
  ObjectLocation loc;
  if (settings_.endpointUrl.empty()) {
    loc.scheme = "https";
    loc.authority = "s3." + settings_.region + ".amazonaws.com";
  } else {
    const auto sep = settings_.endpointUrl.find("://");
    loc.scheme = settings_.endpointUrl.substr(0, sep);
    std::string rest = settings_.endpointUrl.substr(sep + 3);
    loc.authority = rest.substr(0, rest.find('/'));
  }
  const bool virtualHost =
      settings_.addressingStyle == "virtual" ||
      (settings_.addressingStyle == "auto" &&
       hostableBucket(settings_.bucket) && !isAddressHost(loc.authority));
  if (virtualHost) {
    loc.authority = settings_.bucket + "." + loc.authority;
    loc.path = s3::encodeKeyPath(key);
  } else {
    loc.path =
        "/" + s3::uriEncode(settings_.bucket, false) + s3::encodeKeyPath(key);
  }
  return loc;
}

std::string OutputStore::upload(const std::filesystem::path& file,
                                const std::string& jobId,
                                const std::string& contentType) const {
  const std::string key = objectKey(jobId, file.filename().string());
  std::error_code sizeError;
  const auto size = std::filesystem::file_size(file, sizeError);
  std::ifstream in(file, std::ios::binary);
  if (sizeError || !in) {
    throw OutputUploadError("cannot read output file " + file.string());
  }
  // Read at its exact size and moved into the request, so this function
  // holds one copy of a video and not two.
  std::string body(size, '\0');
  if (!in.read(body.data(), static_cast<std::streamsize>(size))) {
    throw OutputUploadError("cannot read output file " + file.string());
  }
  const ObjectLocation loc = locate(key);
  const std::string payloadHash = s3::sha256Hex(body);
  // A minute, plus one second per MB: a large video on a slow link.
  const double timeoutSeconds = 60.0 + static_cast<double>(size) / 1'000'000.0;
  const auto started = std::chrono::steady_clock::now();

  // One request for every attempt: only the date and the signature change.
  auto request = drogon::HttpRequest::newHttpRequest();
  request->setMethod(drogon::Put);
  // The path is already encoded and signed byte for byte.
  request->setPathEncode(false);
  request->setPath(loc.path);
  request->addHeader("host", loc.authority);
  request->setContentTypeString(contentType);
  request->setBody(std::move(body));

  std::string lastError;
  for (int attempt = 1; attempt <= settings_.maxAttempts; ++attempt) {
    if (attempt > 1) {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(200 << std::min(attempt - 2, 4)));
    }
    const std::string date = s3::amzDate(std::chrono::system_clock::now());
    s3::Request toSign;
    toSign.method = "PUT";
    toSign.host = loc.authority;
    toSign.path = loc.path;
    toSign.payloadHash = payloadHash;
    toSign.headers["x-amz-content-sha256"] = payloadHash;
    toSign.headers["x-amz-date"] = date;
    if (!settings_.credentials.sessionToken.empty()) {
      toSign.headers["x-amz-security-token"] =
          settings_.credentials.sessionToken;
    }

    for (const auto& [name, value] : toSign.headers) {
      request->addHeader(name, value);
    }
    request->addHeader("authorization",
                       s3::authorization(toSign, settings_.credentials,
                                         settings_.region, date));

    auto client = drogon::HttpClient::newHttpClient(
        loc.scheme + "://" + loc.authority, uploadLoop(),
        /*useOldTLS=*/false, /*validateCert=*/true);
    auto promise = std::make_shared<
        std::promise<std::pair<drogon::ReqResult, drogon::HttpResponsePtr>>>();
    auto future = promise->get_future();
    client->sendRequest(
        request,
        [promise](drogon::ReqResult result,
                  const drogon::HttpResponsePtr& resp) {
          promise->set_value({result, resp});
        },
        timeoutSeconds);
    if (future.wait_for(std::chrono::duration<double>(timeoutSeconds + 5.0)) !=
        std::future_status::ready) {
      // The client may still be sending the request, so it cannot be signed
      // again for another attempt.
      lastError = "timeout";
      break;
    }
    const auto [result, response] = future.get();
    if (result != drogon::ReqResult::Ok || !response) {
      lastError = "request failed (drogon ReqResult " +
                  std::to_string(static_cast<int>(result)) + ")";
      continue;
    }
    const int status = static_cast<int>(response->statusCode());
    if (status >= 200 && status < 300) {
      TT_LOG_INFO(
          "[OutputStore] Uploaded {} ({} bytes) to s3://{}/{} in {:.2f}s",
          file.filename().string(), size, settings_.bucket, key,
          std::chrono::duration<double>(std::chrono::steady_clock::now() -
                                        started)
              .count());
      return key;
    }
    lastError = "HTTP " + std::to_string(status) + " " +
                errorCode(std::string(response->body()));
    if (!retryable(status)) break;
  }
  throw OutputUploadError("upload of " + file.filename().string() +
                          " to s3://" + settings_.bucket + "/" + key +
                          " failed: " + lastError);
}

std::string OutputStore::presignedUrl(const std::string& key) const {
  return presignedUrl(key, std::chrono::system_clock::now());
}

std::string OutputStore::presignedUrl(
    const std::string& key, std::chrono::system_clock::time_point now) const {
  const ObjectLocation loc = locate(key);
  s3::Request toSign;
  toSign.method = "GET";
  toSign.host = loc.authority;
  toSign.path = loc.path;
  toSign.payloadHash = s3::K_UNSIGNED_PAYLOAD;
  return loc.scheme + "://" + loc.authority + loc.path + "?" +
         s3::presignedQuery(toSign, settings_.credentials, settings_.region,
                            s3::amzDate(now), settings_.urlExpirySeconds);
}

}  // namespace tt::utils
