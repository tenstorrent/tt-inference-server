// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/media_url_downloader.hpp"

#include <drogon/HttpClient.h>
#include <trantor/net/EventLoopThread.h>

#include <algorithm>
#include <future>
#include <memory>

namespace tt::utils::media_url {

namespace {

/** One event loop for every download; started on first use. */
trantor::EventLoop* downloadLoop() {
  static trantor::EventLoopThread thread("MediaUrlLoop");
  static const bool started = [] {
    thread.run();
    return true;
  }();
  (void)started;
  return thread.getLoop();
}

bool isRedirect(int status) {
  return status == 301 || status == 302 || status == 303 || status == 307 ||
         status == 308;
}

const char* resultText(drogon::ReqResult r) {
  switch (r) {
    case drogon::ReqResult::BadResponse:
      return "bad response";
    case drogon::ReqResult::NetworkFailure:
      return "network failure";
    case drogon::ReqResult::BadServerAddress:
      return "bad server address";
    case drogon::ReqResult::Timeout:
      return "timeout";
    case drogon::ReqResult::HandshakeError:
      return "TLS handshake failed";
    case drogon::ReqResult::InvalidCertificate:
      return "invalid certificate";
    case drogon::ReqResult::EncryptionFailure:
      return "TLS error";
    default:
      return "request failed";
  }
}

}  // namespace

std::string downloadMediaUrl(const std::string& url, const std::string& kind,
                             const Config& config,
                             std::chrono::steady_clock::time_point deadline) {
  if (config.timeoutSeconds <= 0) {
    throw MediaUrlError(ErrorKind::Config,
                        "MEDIA_URL_TIMEOUT_SECONDS must be positive");
  }
  const int maxRedirects = std::max(0, config.maxRedirects);
  const std::string safe = redactUrl(url);

  ParsedUrl current = checkPolicy(url, config);
  for (int hop = 0; hop <= maxRedirects; ++hop) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      throw MediaUrlError(ErrorKind::Fetch,
                          "Timed out downloading media URL: " + safe);
    }
    const double remaining =
        std::chrono::duration<double>(deadline - now).count();

    auto client = drogon::HttpClient::newHttpClient(
        current.scheme + "://" + current.authority(), downloadLoop(),
        /*useOldTLS=*/false, /*validateCert=*/true);
    auto request = drogon::HttpRequest::newHttpRequest();
    request->setMethod(drogon::Get);
    // The target goes out as it is: Drogon would percent-encode the path again
    // (`%2F` -> `%252F`), and a presigned URL is signed over the exact bytes.
    request->setPathEncode(false);
    request->setPath(current.target);

    auto promise = std::make_shared<
        std::promise<std::pair<drogon::ReqResult, drogon::HttpResponsePtr>>>();
    auto future = promise->get_future();
    client->sendRequest(
        request,
        [promise](drogon::ReqResult result,
                  const drogon::HttpResponsePtr& resp) {
          promise->set_value({result, resp});
        },
        remaining);
    if (future.wait_for(std::chrono::duration<double>(remaining + 1.0)) !=
        std::future_status::ready) {
      // The callback may still run later; it only holds the shared promise.
      throw MediaUrlError(ErrorKind::Fetch,
                          "Timed out downloading media URL: " + safe);
    }
    const auto [result, response] = future.get();
    if (result != drogon::ReqResult::Ok || !response) {
      throw MediaUrlError(ErrorKind::Fetch,
                          std::string("Failed to download media URL: ") + safe +
                              " (" + resultText(result) + ")");
    }

    const int status = static_cast<int>(response->statusCode());
    if (isRedirect(status)) {
      const std::string location = response->getHeader("location");
      if (location.empty()) {
        throw MediaUrlError(ErrorKind::Fetch,
                            "Media URL returned redirect HTTP " +
                                std::to_string(status) +
                                " without a Location header: " + safe);
      }
      if (hop == maxRedirects) {
        throw MediaUrlError(ErrorKind::Policy,
                            "Media URL exceeded " +
                                std::to_string(maxRedirects) +
                                " redirects: " + safe);
      }
      // Checked before any connection to the destination is made.
      current = checkPolicy(joinRedirect(current, location), config);
      continue;
    }
    if (status >= 400) {
      throw MediaUrlError(
          ErrorKind::Fetch,
          "Media URL returned HTTP " + std::to_string(status) +
              " (an expired presigned URL typically returns 403): " + safe);
    }

    checkContentType(response->getHeader("content-type"), kind, safe);

    const std::string declared = response->getHeader("content-length");
    if (!declared.empty() &&
        declared.find_first_not_of("0123456789") == std::string::npos &&
        declared.size() <= 18 && std::stoull(declared) > config.maxBytes) {
      throw MediaUrlError(
          ErrorKind::TooLarge,
          "Remote media declares " + declared + " bytes, over the " +
              std::to_string(config.maxBytes) + "-byte download cap");
    }
    const auto body = response->getBody();
    if (body.size() > config.maxBytes) {
      throw MediaUrlError(ErrorKind::TooLarge,
                          "Remote media exceeds the " +
                              std::to_string(config.maxBytes) +
                              "-byte download cap");
    }
    return std::string(body);
  }
  throw MediaUrlError(ErrorKind::Fetch, "Media URL redirect loop: " + safe);
}

}  // namespace tt::utils::media_url
