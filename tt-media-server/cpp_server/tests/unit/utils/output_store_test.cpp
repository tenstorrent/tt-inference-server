// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/output_store.hpp"

#include <gtest/gtest.h>
#include <unistd.h>

#include <cstdlib>
#include <fstream>

namespace tt::utils {
namespace {

OutputStoreSettings validSettings() {
  OutputStoreSettings s;
  s.bucket = "my-bucket";
  s.region = "eu-west-1";
  s.credentials = {"AKIAIOSFODNN7EXAMPLE",
                   "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", ""};
  return s;
}

TEST(OutputStoreTest, ObjectKeyIsPrefixJobFile) {
  auto s = validSettings();
  s.prefix = "/outputs/";
  EXPECT_EQ(OutputStore(s).objectKey("job", "v.mp4"), "outputs/job/v.mp4");
  s.prefix = "";
  EXPECT_EQ(OutputStore(s).objectKey("job", "v.mp4"), "job/v.mp4");
}

TEST(OutputStoreTest, AwsUsesTheBucketHost) {
  const auto loc = OutputStore(validSettings()).locate("outputs/j/v.mp4");
  EXPECT_EQ(loc.scheme, "https");
  EXPECT_EQ(loc.authority, "my-bucket.s3.eu-west-1.amazonaws.com");
  EXPECT_EQ(loc.path, "/outputs/j/v.mp4");
}

TEST(OutputStoreTest, AnAddressEndpointUsesPathStyle) {
  auto s = validSettings();
  s.endpointUrl = "http://127.0.0.1:9000";
  const auto loc = OutputStore(s).locate("k");
  EXPECT_EQ(loc.scheme, "http");
  EXPECT_EQ(loc.authority, "127.0.0.1:9000");
  EXPECT_EQ(loc.path, "/my-bucket/k");
}

TEST(OutputStoreTest, ANamedEndpointUsesPathStyle) {
  auto s = validSettings();
  s.endpointUrl = "http://minio:9000";
  const auto loc = OutputStore(s).locate("k");
  EXPECT_EQ(loc.authority, "minio:9000");
  EXPECT_EQ(loc.path, "/my-bucket/k");
}

TEST(OutputStoreTest, AddressingStyleCanBeForced) {
  auto s = validSettings();
  s.addressingStyle = "path";
  EXPECT_EQ(OutputStore(s).locate("k").authority, "s3.eu-west-1.amazonaws.com");
  EXPECT_EQ(OutputStore(s).locate("k").path, "/my-bucket/k");
  s.addressingStyle = "virtual";
  s.endpointUrl = "https://store.example.com";
  EXPECT_EQ(OutputStore(s).locate("k").authority,
            "my-bucket.store.example.com");
  s.endpointUrl = "http://127.0.0.1:9000";
  EXPECT_EQ(OutputStore(s).locate("k").authority, "my-bucket.127.0.0.1:9000");
}

TEST(OutputStoreTest, ADottedBucketUsesPathStyle) {
  auto s = validSettings();
  s.bucket = "my.bucket";
  const auto loc = OutputStore(s).locate("k");
  EXPECT_EQ(loc.authority, "s3.eu-west-1.amazonaws.com");
  EXPECT_EQ(loc.path, "/my.bucket/k");
}

TEST(OutputStoreTest, PresignedUrlIsSignedLocally) {
  auto s = validSettings();
  s.endpointUrl = "http://127.0.0.1:9000";
  s.urlExpirySeconds = 3600;
  s.credentials.sessionToken = "TOKEN/with+chars=";
  const auto when = std::chrono::system_clock::from_time_t(1369353600);
  const std::string url =
      OutputStore(s).presignedUrl("outputs/a b/\xc3\xa9.mp4", when);
  // Same signature as s3_signer_test's botocore vector for this object.
  EXPECT_EQ(url.rfind("http://127.0.0.1:9000/my-bucket/outputs/a%20b/"
                      "%C3%A9.mp4?X-Amz-Algorithm=AWS4-HMAC-SHA256&",
                      0),
            0u)
      << url;
  EXPECT_NE(
      url.find(
          "X-Amz-Signature="
          "99520dae5774d1bebf6f7ef0c71fea6590e5dea8d208b927c362afa7b9c1b642"),
      std::string::npos)
      << url;
}

TEST(OutputStoreTest, ABrokenConfigurationIsRefused) {
  auto noBucket = validSettings();
  noBucket.bucket = "";
  auto expiryZero = validSettings();
  expiryZero.urlExpirySeconds = 0;
  auto expiryOverAWeek = validSettings();
  expiryOverAWeek.urlExpirySeconds = s3::K_MAX_PRESIGN_SECONDS + 1;
  auto noAttempts = validSettings();
  noAttempts.maxAttempts = 0;
  auto badStyle = validSettings();
  badStyle.addressingStyle = "dns";
  auto badEndpoint = validSettings();
  badEndpoint.endpointUrl = "127.0.0.1:9000";
  auto noKey = validSettings();
  noKey.credentials.secretAccessKey = "";
  for (const auto& s : {noBucket, expiryZero, expiryOverAWeek, noAttempts,
                        badStyle, badEndpoint, noKey}) {
    EXPECT_THROW(OutputStore{s}, OutputStoreConfigError);
  }
  auto weekLong = validSettings();
  weekLong.urlExpirySeconds = s3::K_MAX_PRESIGN_SECONDS;
  EXPECT_NO_THROW(OutputStore{weekLong});
}

class OutputStoreEnvTest : public ::testing::Test {
 protected:
  void TearDown() override {
    for (const char* name : {"OUTPUT_STORE", "S3_BUCKET", "S3_PREFIX",
                             "S3_REGION", "S3_URL_EXPIRY_SECONDS",
                             "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"}) {
      ::unsetenv(name);
    }
  }
};

TEST_F(OutputStoreEnvTest, LocalStoreIsNoStore) {
  ::unsetenv("OUTPUT_STORE");
  EXPECT_EQ(OutputStore::fromEnv(), nullptr);
  ::setenv("OUTPUT_STORE", "local", 1);
  EXPECT_EQ(OutputStore::fromEnv(), nullptr);
}

TEST_F(OutputStoreEnvTest, S3StoreReadsTheSettings) {
  ::setenv("OUTPUT_STORE", "s3", 1);
  ::setenv("S3_BUCKET", "b-1", 1);
  ::setenv("S3_PREFIX", "", 1);
  ::setenv("S3_REGION", "ap-south-1", 1);
  ::setenv("S3_URL_EXPIRY_SECONDS", "60", 1);
  ::setenv("AWS_ACCESS_KEY_ID", "id", 1);
  ::setenv("AWS_SECRET_ACCESS_KEY", "secret", 1);
  const auto store = OutputStore::fromEnv();
  ASSERT_NE(store, nullptr);
  EXPECT_EQ(store->settings().bucket, "b-1");
  EXPECT_EQ(store->settings().region, "ap-south-1");
  EXPECT_EQ(store->settings().urlExpirySeconds, 60);
  EXPECT_EQ(store->objectKey("j", "f"), "j/f");
}

TEST_F(OutputStoreEnvTest, AnUnknownStoreOrBadNumberIsRefused) {
  ::setenv("OUTPUT_STORE", "gcs", 1);
  EXPECT_THROW(OutputStore::fromEnv(), OutputStoreConfigError);
  ::setenv("OUTPUT_STORE", "s3", 1);
  ::setenv("S3_BUCKET", "b-1", 1);
  ::setenv("AWS_ACCESS_KEY_ID", "id", 1);
  ::setenv("AWS_SECRET_ACCESS_KEY", "secret", 1);
  ::setenv("S3_URL_EXPIRY_SECONDS", "1h", 1);
  EXPECT_THROW(OutputStore::fromEnv(), OutputStoreConfigError);
}

TEST(OutputStoreUploadTest, AnUnreachableStoreFailsTheUpload) {
  auto s = validSettings();
  s.endpointUrl = "http://127.0.0.1:1";
  s.maxAttempts = 2;
  const auto file =
      std::filesystem::temp_directory_path() /
      ("output_store_test_" + std::to_string(::getpid()) + ".mp4");
  std::ofstream(file) << "not a video";
  EXPECT_THROW(OutputStore(s).upload(file, "job", "video/mp4"),
               OutputUploadError);
  std::filesystem::remove(file);
}

TEST(OutputStoreUploadTest, AMissingFileFailsTheUpload) {
  EXPECT_THROW(OutputStore(validSettings())
                   .upload("/nonexistent/v.mp4", "job", "video/mp4"),
               OutputUploadError);
}

}  // namespace
}  // namespace tt::utils
