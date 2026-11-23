// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include <gtest/gtest.h>

#include "utils/media_url_policy.hpp"

using namespace tt::utils::media_url;

namespace {

Config allowing(const std::string& domains) {
  Config c;
  c.allowedDomains = domains;
  return c;
}

void expectRefused(const std::string& url, const Config& config,
                   const std::string& text, int status = 400) {
  try {
    checkPolicy(url, config);
    FAIL() << "accepted: " << url;
  } catch (const MediaUrlError& e) {
    EXPECT_EQ(e.status(), status) << url;
    EXPECT_NE(std::string(e.what()).find(text), std::string::npos)
        << url << " -> " << e.what();
  }
}

}  // namespace

TEST(MediaUrlPolicy, NothingIsAllowedWithoutAList) {
  expectRefused("https://bucket.s3.amazonaws.com/a.png", Config{},
                "requires MEDIA_URL_ALLOWED_DOMAINS");
}

TEST(MediaUrlPolicy, CanBeSwitchedOff) {
  Config c = allowing("example.com");
  c.enabled = false;
  expectRefused("https://example.com/a.png", c, "disabled on this server");
}

TEST(MediaUrlPolicy, ExactHostAndWildcard) {
  const Config c = allowing("a.example.com, *.s3.us-east-1.amazonaws.com");
  EXPECT_EQ(checkPolicy("https://a.example.com/x.png", c).host, "a.example.com");
  EXPECT_NO_THROW(checkPolicy("https://bucket.s3.us-east-1.amazonaws.com/x", c));
  EXPECT_NO_THROW(checkPolicy("https://a.b.s3.us-east-1.amazonaws.com/x", c));
  // case and a trailing dot do not matter
  EXPECT_NO_THROW(checkPolicy("HTTPS://A.Example.COM./x", c));
  // the bare suffix, a look-alike and a sibling are not on the list
  expectRefused("https://s3.us-east-1.amazonaws.com/x", c, "not in the allowed");
  expectRefused("https://evil-s3.us-east-1.amazonaws.com/x", c,
                "not in the allowed");
  expectRefused("https://b.example.com/x", c, "not in the allowed");
  expectRefused("https://a.example.com.evil.net/x", c, "not in the allowed");
}

TEST(MediaUrlPolicy, OnlyHttpAndHttps) {
  const Config c = allowing("example.com");
  expectRefused("ftp://example.com/a.png", c, "must be http(s)");
  expectRefused("file:///etc/passwd", c, "must be http(s)");
  EXPECT_NO_THROW(checkPolicy("http://example.com/a.png", c));
}

TEST(MediaUrlPolicy, CredentialsAndOddHostsAreRefused) {
  const Config c = allowing("example.com");
  // `example.com@evil.net` is a host evil.net with the user name example.com
  expectRefused("https://example.com@evil.net/a.png", c, "credentials");
  expectRefused("https://user:pass@example.com/a.png", c, "credentials");
  expectRefused("https://example.com:99999/a.png", c, "Invalid port");
  expectRefused("https://example.com:/a.png", c, "Invalid port");
  expectRefused("https://exa mple.com/a.png", c, "Invalid media URL");
  expectRefused("https://example.com\\@evil.net/", c, "Invalid media URL");
  expectRefused("https:///a.png", c, "with a hostname");
}

TEST(MediaUrlPolicy, IpLiteralsAreComparedInCanonicalForm) {
  const Config c = allowing("127.0.0.1, [::1]");
  EXPECT_NO_THROW(checkPolicy("http://127.0.0.1:8080/a.png", c));
  EXPECT_NO_THROW(checkPolicy("http://[::1]:8080/a.png", c));
  // a different spelling of 127.0.0.1 is not on the list
  expectRefused("http://2130706433/a.png", c, "not in the allowed");
  expectRefused("http://127.0.0.2/a.png", c, "not in the allowed");
}

TEST(MediaUrlPolicy, ABareStarCannotBeListed) {
  expectRefused("https://example.com/a.png", allowing("*"),
                "bare '*' entries are not allowed", 500);
  expectRefused("https://example.com/a.png", allowing("example.com,*."),
                "Misconfigured MEDIA_URL_ALLOWED_DOMAINS", 500);
}

TEST(MediaUrlPolicy, ParsesPortPathAndQuery) {
  const ParsedUrl u = parseUrl("https://h.example.com:8443/a/b.png?X-Sig=1#frag");
  EXPECT_EQ(u.scheme, "https");
  EXPECT_EQ(u.host, "h.example.com");
  EXPECT_EQ(u.port, 8443);
  EXPECT_EQ(u.target, "/a/b.png?X-Sig=1");
  EXPECT_EQ(u.authority(), "h.example.com:8443");
  EXPECT_EQ(parseUrl("http://h.example.com").target, "/");
  EXPECT_EQ(parseUrl("http://h.example.com?a=1").target, "/?a=1");
}

TEST(MediaUrlPolicy, TheQueryNeverReachesAMessage) {
  EXPECT_EQ(redactUrl("https://u:p@h.example.com/a.png?X-Amz-Signature=secret#f"),
            "https://h.example.com/a.png");
  expectRefused("https://evil.net/a.png?X-Amz-Signature=secret",
                allowing("example.com"), "evil.net");
  try {
    checkPolicy("ftp://h/a.png?X-Amz-Signature=secret", allowing("h"));
  } catch (const MediaUrlError& e) {
    EXPECT_EQ(std::string(e.what()).find("secret"), std::string::npos);
  }
}

TEST(MediaUrlPolicy, RedirectsAreJoinedAgainstTheAnsweringUrl) {
  const ParsedUrl base = parseUrl("https://h.example.com:8443/dir/a.png?x=1");
  EXPECT_EQ(joinRedirect(base, "https://other.example.com/b.png"),
            "https://other.example.com/b.png");
  EXPECT_EQ(joinRedirect(base, "//cdn.example.com/b.png"),
            "https://cdn.example.com/b.png");
  EXPECT_EQ(joinRedirect(base, "/b.png"), "https://h.example.com:8443/b.png");
  EXPECT_EQ(joinRedirect(base, "b.png"),
            "https://h.example.com:8443/dir/b.png");
}
