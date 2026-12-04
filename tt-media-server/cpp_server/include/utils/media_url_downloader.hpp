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
 *  The body is read whole and then compared with `maxBytes` (a `Content-Length`
 *  over the cap is refused first, but the HTTP client does not stream), so the
 *  allowed list is what keeps a hostile origin out. */
std::string downloadMediaUrl(const std::string& url, const std::string& kind,
                             const Config& config,
                             std::chrono::steady_clock::time_point deadline);

}  // namespace tt::utils::media_url
