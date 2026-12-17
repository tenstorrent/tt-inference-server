// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

// The expected signatures are AWS's own examples (examplebucket, 2013-05-24)
// and what botocore 1.x signs for the same inputs.

#include "utils/s3_signer.hpp"

#include <gtest/gtest.h>

namespace tt::utils::s3 {
namespace {

const Credentials K_EXAMPLE_KEY{"AKIAIOSFODNN7EXAMPLE",
                                "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", ""};
constexpr const char* K_EXAMPLE_DATE = "20130524T000000Z";
constexpr const char* K_EMPTY_SHA =
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";

TEST(S3SignerTest, Sha256OfNothing) { EXPECT_EQ(sha256Hex(""), K_EMPTY_SHA); }

TEST(S3SignerTest, UriEncodeKeepsOnlyUnreserved) {
  EXPECT_EQ(uriEncode("aZ09-_.~", false), "aZ09-_.~");
  EXPECT_EQ(uriEncode("a b/c$+=", false), "a%20b%2Fc%24%2B%3D");
  EXPECT_EQ(uriEncode("a b/c", true), "a%20b/c");
  EXPECT_EQ(uriEncode("\xc3\xa9", false), "%C3%A9");
  EXPECT_EQ(encodeKeyPath("outputs/a b/\xc3\xa9.mp4"),
            "/outputs/a%20b/%C3%A9.mp4");
}

TEST(S3SignerTest, AmzDateIsUtc) {
  const auto when = std::chrono::system_clock::from_time_t(1369353600);
  EXPECT_EQ(amzDate(when), K_EXAMPLE_DATE);
}

TEST(S3SignerTest, AuthorizationMatchesTheAwsGetObjectExample) {
  Request request;
  request.method = "GET";
  request.host = "examplebucket.s3.amazonaws.com";
  request.path = "/test.txt";
  request.headers = {{"range", "bytes=0-9"},
                     {"x-amz-content-sha256", K_EMPTY_SHA},
                     {"x-amz-date", K_EXAMPLE_DATE}};
  request.payloadHash = K_EMPTY_SHA;
  EXPECT_EQ(
      authorization(request, K_EXAMPLE_KEY, "us-east-1", K_EXAMPLE_DATE),
      "AWS4-HMAC-SHA256 "
      "Credential=AKIAIOSFODNN7EXAMPLE/20130524/us-east-1/s3/aws4_request,"
      "SignedHeaders=host;range;x-amz-content-sha256;x-amz-date,"
      "Signature="
      "f0e8bdb87c964420e857bd35b5d6ed310bd44f0170aba48dd91039c6036bdb41");
}

TEST(S3SignerTest, AuthorizationOfAnUploadMatchesBotocore) {
  // What OutputStore::upload sends: path style, a port, a session token.
  const Credentials key{K_EXAMPLE_KEY.accessKeyId,
                        K_EXAMPLE_KEY.secretAccessKey, "TOKEN/with+chars="};
  const std::string bodySha = sha256Hex("Welcome to Amazon S3.");
  ASSERT_EQ(bodySha,
            "44ce7dd67c959e0d3524ffac1771dfbba87d2b6b4b4e99e42034a8b803f8b072");
  Request request;
  request.method = "PUT";
  request.host = "127.0.0.1:9000";
  request.path = "/my-bucket/outputs/job/v.mp4";
  request.headers = {{"x-amz-content-sha256", bodySha},
                     {"x-amz-date", K_EXAMPLE_DATE},
                     {"x-amz-security-token", key.sessionToken}};
  request.payloadHash = bodySha;
  const std::string header =
      authorization(request, key, "eu-west-1", K_EXAMPLE_DATE);
  EXPECT_NE(header.find("SignedHeaders=host;x-amz-content-sha256;x-amz-date;"
                        "x-amz-security-token,"),
            std::string::npos)
      << header;
  EXPECT_NE(
      header.find(
          "Signature="
          "9e1bd93b14be0ffa31d728f31d21104456385c1628c6e4ea5896a4d29bc8dff3"),
      std::string::npos)
      << header;
}

TEST(S3SignerTest, PresignedQueryMatchesTheAwsExample) {
  Request request;
  request.method = "GET";
  request.host = "examplebucket.s3.amazonaws.com";
  request.path = "/test.txt";
  request.payloadHash = K_UNSIGNED_PAYLOAD;
  EXPECT_EQ(
      presignedQuery(request, K_EXAMPLE_KEY, "us-east-1", K_EXAMPLE_DATE,
                     86400),
      "X-Amz-Algorithm=AWS4-HMAC-SHA256"
      "&X-Amz-Credential=AKIAIOSFODNN7EXAMPLE%2F20130524%2Fus-east-1%2Fs3%"
      "2Faws4_request"
      "&X-Amz-Date=20130524T000000Z&X-Amz-Expires=86400"
      "&X-Amz-SignedHeaders=host"
      "&X-Amz-Signature="
      "aeeed9bbccd4d02ee5c0109b86d86835f995330da4c265957d157751f604d404");
}

TEST(S3SignerTest, PresignedQueryWithATokenMatchesBotocore) {
  const Credentials key{K_EXAMPLE_KEY.accessKeyId,
                        K_EXAMPLE_KEY.secretAccessKey, "TOKEN/with+chars="};
  Request request;
  request.method = "GET";
  request.host = "127.0.0.1:9000";
  request.path = "/my-bucket/outputs/a%20b/%C3%A9.mp4";
  request.payloadHash = K_UNSIGNED_PAYLOAD;
  const std::string query =
      presignedQuery(request, key, "eu-west-1", K_EXAMPLE_DATE, 3600);
  EXPECT_NE(query.find("&X-Amz-Security-Token=TOKEN%2Fwith%2Bchars%3D"),
            std::string::npos)
      << query;
  EXPECT_NE(
      query.find(
          "&X-Amz-Signature="
          "99520dae5774d1bebf6f7ef0c71fea6590e5dea8d208b927c362afa7b9c1b642"),
      std::string::npos)
      << query;
}

TEST(S3SignerTest, HeaderValuesAreTrimmedBeforeSigning) {
  Request plain;
  plain.method = "GET";
  plain.host = "examplebucket.s3.amazonaws.com";
  plain.path = "/test.txt";
  plain.headers = {{"range", "bytes=0-9"},
                   {"x-amz-content-sha256", K_EMPTY_SHA},
                   {"x-amz-date", K_EXAMPLE_DATE}};
  plain.payloadHash = K_EMPTY_SHA;
  Request padded = plain;
  padded.headers["range"] = "  bytes=0-9  ";
  EXPECT_EQ(authorization(plain, K_EXAMPLE_KEY, "us-east-1", K_EXAMPLE_DATE),
            authorization(padded, K_EXAMPLE_KEY, "us-east-1", K_EXAMPLE_DATE));
}

}  // namespace
}  // namespace tt::utils::s3
