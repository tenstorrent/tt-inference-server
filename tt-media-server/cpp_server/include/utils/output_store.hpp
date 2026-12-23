// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <chrono>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stdexcept>
#include <string>

#include "utils/s3_signer.hpp"

/**
 * Publishes generation outputs to S3-compatible storage when OUTPUT_STORE is
 * `s3`, and signs the URLs clients download them by. Same settings, object
 * keys and URLs as the Python server (tt-media-server/utils/output_store.py).
 */
namespace tt::utils {

/** A configuration that would fail on the first job. */
class OutputStoreConfigError : public std::invalid_argument {
 public:
  using std::invalid_argument::invalid_argument;
};

/** An upload that failed after every attempt. */
class OutputUploadError : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

struct OutputStoreSettings {
  std::string bucket;
  std::string prefix = "outputs";
  std::string endpointUrl;  // empty: https://s3.<region>.amazonaws.com
  std::string region;
  std::string addressingStyle = "auto";  // auto, path, virtual
  int64_t urlExpirySeconds = 3600;
  int maxAttempts = 3;
  s3::Credentials credentials;

  /** OUTPUT_STORE, S3_BUCKET, S3_PREFIX, S3_ENDPOINT_URL, S3_REGION (else
   *  AWS_REGION, AWS_DEFAULT_REGION, us-east-1), S3_ADDRESSING_STYLE,
   *  S3_URL_EXPIRY_SECONDS, S3_MAX_ATTEMPTS, and the key from
   *  AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_SESSION_TOKEN. */
  static OutputStoreSettings fromEnv();

  /** Throws OutputStoreConfigError, like Python check_settings(). */
  void check() const;
};

/** Where an object lives: the base URL to connect to and the request target.
 */
struct ObjectLocation {
  std::string scheme;     // http or https
  std::string authority;  // host[:port], also the signed Host header
  std::string path;       // URI-encoded
};

class OutputStore {
 public:
  explicit OutputStore(OutputStoreSettings settings);

  /** nullptr when OUTPUT_STORE is not `s3`. Throws OutputStoreConfigError. */
  static std::unique_ptr<OutputStore> fromEnv();

  /** `{prefix}/{jobId}/{fileName}`; no prefix when S3_PREFIX is empty. */
  std::string objectKey(const std::string& jobId,
                        const std::string& fileName) const;

  ObjectLocation locate(const std::string& key) const;

  /** Copies one output file to the bucket; returns its object key. Blocks
   *  until it is stored. Throws OutputUploadError. */
  std::string upload(const std::filesystem::path& file,
                     const std::string& jobId,
                     const std::string& contentType) const;

  /** A GET URL for the object, signed locally: no call to the store. */
  std::string presignedUrl(const std::string& key) const;
  std::string presignedUrl(const std::string& key,
                           std::chrono::system_clock::time_point now) const;

  const OutputStoreSettings& settings() const { return settings_; }

 private:
  OutputStoreSettings settings_;
};

}  // namespace tt::utils
