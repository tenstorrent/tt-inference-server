// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <chrono>
#include <string>

#include "utils/media_url_policy.hpp"

namespace tt::utils::media_url {

/** Downloads one media asset (`kind`: "image", "video" or "audio", what the
 *  field holds) under `config`'s policy; blocks the calling
 *  thread (call it from a helper thread, never from an HTTP handler thread).
 *
 *  Redirects are followed by hand (301/302/303/307/308, at most
 *  `maxRedirects`) so every destination is checked against the policy before a
 *  connection is made. `deadline` is shared by all the URLs of one request, as
 *  in Python. Throws MediaUrlError: Policy (400), TooLarge (413), Fetch (422).
 *
 * Reject an oversized Content-Length and stop receiving as soon as a
 * write would exceed maxBytes, including chunked and close-delimited bodies. */
std::string downloadMediaUrl(const std::string& url, const std::string& kind,
                             const Config& config,
                             std::chrono::steady_clock::time_point deadline);

}  // namespace tt::utils::media_url
