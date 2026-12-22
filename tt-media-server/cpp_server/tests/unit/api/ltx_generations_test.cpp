// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "domain/video/ltx_generations.hpp"

#include <gtest/gtest.h>
#include <json/json.h>

#include <set>
#include <string>
#include <vector>

#include "domain/video/video_job.hpp"
#include "domain/video_generate_request.hpp"

using tt::domain::VideoGenerateRequest;
using tt::domain::video::ltxBody;
using tt::domain::video::ltxGenerationsJob;
using tt::domain::video::ValidationErrors;

namespace {

// The usual request of the spec tests (test_module/_test_common/
// video_generation_api.py).
Json::Value clientBody() {
  Json::Value b;
  b["prompt"] = "A fishing boat rocks in a harbour at dawn";
  b["seed"] = 42;
  return b;
}

/** The (field, type) of each error ltxBody reports for `body`. */
std::set<std::pair<std::string, std::string>> errorsOf(
    const Json::Value& body) {
  try {
    ltxBody(body);
  } catch (const ValidationErrors& e) {
    std::set<std::pair<std::string, std::string>> found;
    for (const auto& error : e.detail()) {
      EXPECT_EQ(error["loc"][0].asString(), "body");
      EXPECT_TRUE(error["msg"].isString());
      found.emplace(error["loc"].size() > 1 ? error["loc"][1].asString() : "",
                    error["type"].asString());
    }
    return found;
  }
  ADD_FAILURE() << "expected a refusal";
  return {};
}

}  // namespace

TEST(LtxGenerations, ClientBodyBecomesATextBody) {
  const Json::Value out = ltxBody(clientBody());
  EXPECT_EQ(out["prompt"].asString(),
            "A fishing boat rocks in a harbour at dawn");
  EXPECT_EQ(out["seed"].asInt64(), 42);
  EXPECT_EQ(out["aspect_ratio"].asString(), "16:9");
  EXPECT_EQ(out["width"].asInt(), 1920);
  EXPECT_EQ(out["height"].asInt(), 1088);
  EXPECT_EQ(out["fps"].asInt(), 25);
  EXPECT_EQ(out["num_frames"].asInt(), 153);
  EXPECT_TRUE(out["async"].asBool());
  EXPECT_FALSE(out.isMember("image_prompts"));
  // The result is a request the video path accepts.
  EXPECT_NO_THROW(VideoGenerateRequest::fromJson(out, 1));
}

TEST(LtxGenerations, TheOneShapeMayBeStatedInFull) {
  Json::Value b = clientBody();
  b["aspect_ratio"] = "16:9";
  b["size"] = "1080p";
  b["duration"] = 6;
  b["fps"] = 25;
  const Json::Value out = ltxBody(b);
  EXPECT_EQ(out["num_frames"].asInt(), 153);
  EXPECT_FALSE(out.isMember("size"));
  EXPECT_FALSE(out.isMember("duration"));
}

TEST(LtxGenerations, ARequestWithoutASeedGetsOne) {
  Json::Value b = clientBody();
  b.removeMember("seed");
  const Json::Value out = ltxBody(b);
  ASSERT_TRUE(out["seed"].isIntegral());
  EXPECT_GE(out["seed"].asInt64(), 0);
  EXPECT_LE(out["seed"].asInt64(), 2147483647);

  b["seed"] = Json::nullValue;
  EXPECT_TRUE(ltxBody(b)["seed"].isIntegral());
}

TEST(LtxGenerations, RefusesWhatPythonRefuses) {
  using Errors = std::set<std::pair<std::string, std::string>>;
  Json::Value b = clientBody();
  b.removeMember("prompt");
  EXPECT_EQ(errorsOf(b), (Errors{{"prompt", "missing"}}));

  b = clientBody();
  b["prompt"] = "";
  EXPECT_EQ(errorsOf(b), (Errors{{"prompt", "string_too_short"}}));

  b = clientBody();
  b["prompt"] = 3;
  EXPECT_EQ(errorsOf(b), (Errors{{"prompt", "string_type"}}));

  for (const char* name : {"num_inference_steps", "guidance_scale",
                           "negative_prompt", "first_frame", "images"}) {
    b = clientBody();
    b[name] = 1;
    EXPECT_EQ(errorsOf(b), (Errors{{name, "extra_forbidden"}})) << name;
  }

  const std::vector<std::pair<const char*, Json::Value>> literals = {
      {"aspect_ratio", "9:16"},
      {"aspect_ratio", Json::nullValue},
      {"size", "4K"},
      {"duration", 5},
      {"duration", 7},
      {"duration", "6"},
      {"duration", Json::Value::maxUInt64},
      {"fps", Json::Value::maxUInt64},
      {"fps", 24},
      {"fps", true}};
  for (const auto& [name, value] : literals) {
    b = clientBody();
    b[name] = value;
    EXPECT_EQ(errorsOf(b), (Errors{{name, "literal_error"}})) << name;
  }

  b = clientBody();
  b["seed"] = -1;
  EXPECT_EQ(errorsOf(b), (Errors{{"seed", "greater_than_equal"}}));
  b["seed"] = static_cast<Json::Int64>(2147483648LL);
  EXPECT_EQ(errorsOf(b), (Errors{{"seed", "less_than_equal"}}));
  b["seed"] = "42";
  EXPECT_EQ(errorsOf(b), (Errors{{"seed", "int_type"}}));

  EXPECT_EQ(errorsOf(Json::Value(Json::arrayValue)),
            (Errors{{"", "dict_type"}}));
}

TEST(LtxGenerations, EveryProblemIsReported) {
  Json::Value b = clientBody();
  b["aspect_ratio"] = "9:16";
  b["size"] = "4K";
  b["steps"] = 8;
  EXPECT_EQ(errorsOf(b), (std::set<std::pair<std::string, std::string>>{
                             {"aspect_ratio", "literal_error"},
                             {"size", "literal_error"},
                             {"steps", "extra_forbidden"}}));
}

TEST(LtxGenerations, JobShape) {
  tt::domain::video::VideoJob job;
  job.taskId = 7;
  job.uuid = "abc";
  job.model = "whatever";
  job.status = tt::domain::video::JobStatus::QUEUED;
  job.createdAt = 100;
  job.requestParameters = ltxBody(clientBody());

  Json::Value out = ltxGenerationsJob(job.toPublicJson(), 86400);
  EXPECT_EQ(out["id"].asString(), "abc");
  EXPECT_EQ(out["model"].asString(), "lightricks/ltx-2.3-fast");
  EXPECT_EQ(out["status"].asString(), "queued");
  EXPECT_EQ(out["created_at"].asInt64(), 100);
  EXPECT_FALSE(out.isMember("outputs"));
  EXPECT_FALSE(out.isMember("completed_at"));
  EXPECT_FALSE(out.isMember("expires_at"));

  job.status = tt::domain::video::JobStatus::COMPLETED;
  job.completedAt = 160;
  out = ltxGenerationsJob(job.toPublicJson(), 86400);
  EXPECT_EQ(out["completed_at"].asInt64(), 160);
  EXPECT_EQ(out["expires_at"].asInt64(), 160 + 86400);
  ASSERT_EQ(out["outputs"].size(), 1u);
  const Json::Value& o = out["outputs"][0];
  EXPECT_EQ(o["type"].asString(), "video");
  EXPECT_EQ(o["url"].asString(), "v1/jobs/abc/content/0");
  EXPECT_EQ(o["content_type"].asString(), "video/mp4");
  EXPECT_EQ(o["seed"].asInt64(), 42);
  EXPECT_EQ(o["prompt"].asString(),
            "A fishing boat rocks in a harbour at dawn");
  EXPECT_EQ(o["width"].asInt(), 1920);
  EXPECT_EQ(o["height"].asInt(), 1088);
  EXPECT_EQ(o["fps"].asInt(), 25);
  EXPECT_EQ(o["num_frames"].asInt(), 153);
  EXPECT_DOUBLE_EQ(o["duration"].asDouble(), 6.12);
  EXPECT_EQ(o["audio"]["codec"].asString(), "aac");
  EXPECT_EQ(o["audio"]["sample_rate"].asInt(), 48000);
  EXPECT_EQ(o["audio"]["channels"].asInt(), 2);

  const std::string url = "https://store.example/video.mp4?X-Amz-Signature=abc";
  out = ltxGenerationsJob(job.toPublicJson(), 86400, url);
  EXPECT_EQ(out["outputs"][0]["url"].asString(), url);

  job.status = tt::domain::video::JobStatus::FAILED;
  job.errorCode = "processing_error";
  job.errorMessage = "boom";
  out = ltxGenerationsJob(job.toPublicJson(), 3600);
  EXPECT_EQ(out["status"].asString(), "failed");
  EXPECT_EQ(out["error"]["code"].asString(), "processing_error");
  EXPECT_EQ(out["expires_at"].asInt64(), 160 + 3600);
  EXPECT_FALSE(out.isMember("outputs"));
}
