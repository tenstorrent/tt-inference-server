// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/media_url_downloader.hpp"

#include <curl/curl.h>

#include <algorithm>
#include <memory>
#include <utility>

namespace tt::utils::media_url {

namespace {

struct Download {
  size_t limit;
  std::string body;
  bool tooLarge = false;
};

// libcurl delivers bytes (size is always 1). Stop before appending a
// chunk that crosses the limit, even without a Content-Length header.
size_t receive(char* bytes, size_t, size_t count, void* context) noexcept {
  auto& download = *static_cast<Download*>(context);
  if (count > download.limit - download.body.size()) {
    download.tooLarge = true;
    return 0;
  }
  try {
    download.body.append(bytes, count);
    return count;
  } catch (...) {
    // Do not let allocation failures unwind through the C callback.
    return 0;
  }
}

bool isRedirect(int status) {
  return status == 301 || status == 302 || status == 303 || status == 307 ||
         status == 308;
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
  static const auto initialized = curl_global_init(CURL_GLOBAL_DEFAULT);
  if (initialized != CURLE_OK) {
    throw MediaUrlError(ErrorKind::Fetch, "Cannot initialize media downloader");
  }
  for (int hop = 0; hop <= maxRedirects; ++hop) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      throw MediaUrlError(ErrorKind::Fetch,
                          "Timed out downloading media URL: " + safe);
    }
    const auto remaining =
        std::chrono::ceil<std::chrono::milliseconds>(deadline - now);
    Download download{config.maxBytes, {}};
    std::unique_ptr<CURL, decltype(&curl_easy_cleanup)> client(
        curl_easy_init(), curl_easy_cleanup);
    auto* handle = client.get();
    if (!handle) {
      throw MediaUrlError(ErrorKind::Fetch, "Cannot create media downloader");
    }
    const auto address =
        current.scheme + "://" + current.authority() + current.target;
    auto set = [handle](CURLoption option, auto value) {
      if (curl_easy_setopt(handle, option, value) != CURLE_OK) {
        throw MediaUrlError(ErrorKind::Fetch,
                            "Cannot configure media downloader");
      }
    };
    // Keep the signed path and query intact. Validate every redirect ourselves.
    set(CURLOPT_URL, address.c_str());
    set(CURLOPT_PATH_AS_IS, 1L);
    set(CURLOPT_PROXY, "");
    set(CURLOPT_FOLLOWLOCATION, 0L);
    set(CURLOPT_NOSIGNAL, 1L);
    set(CURLOPT_TIMEOUT_MS, static_cast<long>(remaining.count()));
    set(CURLOPT_MAXFILESIZE_LARGE, static_cast<curl_off_t>(config.maxBytes));
    set(CURLOPT_WRITEFUNCTION, &receive);
    set(CURLOPT_WRITEDATA, &download);
    const auto result = curl_easy_perform(handle);
    if (download.tooLarge || result == CURLE_FILESIZE_EXCEEDED) {
      throw MediaUrlError(ErrorKind::TooLarge,
                          "Remote media exceeds the " +
                              std::to_string(config.maxBytes) +
                              "-byte download cap");
    }
    if (result != CURLE_OK) {
      throw MediaUrlError(ErrorKind::Fetch,
                          "Failed to download media URL: " + safe + " (" +
                              curl_easy_strerror(result) + ")");
    }
    long status = 0;
    curl_easy_getinfo(handle, CURLINFO_RESPONSE_CODE, &status);
    if (isRedirect(status)) {
      char* location = nullptr;
      curl_easy_getinfo(handle, CURLINFO_REDIRECT_URL, &location);
      if (!location || !*location) {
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
      current = checkPolicy(location, config);
      continue;
    }
    if (status >= 400) {
      throw MediaUrlError(
          ErrorKind::Fetch,
          "Media URL returned HTTP " + std::to_string(status) +
              " (an expired presigned URL typically returns 403): " + safe);
    }

    char* contentType = nullptr;
    curl_easy_getinfo(handle, CURLINFO_CONTENT_TYPE, &contentType);
    checkContentType(contentType ? contentType : "", kind, safe);
    return std::move(download.body);
  }
  throw MediaUrlError(ErrorKind::Fetch, "Media URL redirect loop: " + safe);
}

}  // namespace tt::utils::media_url
