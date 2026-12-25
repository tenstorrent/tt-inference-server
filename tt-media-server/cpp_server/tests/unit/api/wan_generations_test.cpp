// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "domain/video/wan_generations.hpp"

#include <gtest/gtest.h>
#include <json/json.h>

#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "domain/video/video_job.hpp"
#include "domain/video_generate_request.hpp"

using tt::domain::VideoGenerateRequest;
using tt::domain::video::kGenerationsSeedMax;
using tt::domain::video::MediaRequestError;
using tt::domain::video::ValidationErrors;
using tt::domain::video::wanGenerationsJob;
using tt::domain::video::wanI2VBody;

namespace {

// What the Python evals and benchmarks send (test_module/_test_common/
// video_generation_routing.py).
Json::Value clientBody() {
  Json::Value b;
  b["prompt"] = "a red fox running through snow";
  b["negative_prompt"] = "blurry, low quality, distorted";
  b["seed"] = 42;
  b["first_frame"] = "data:image/jpeg;base64,QUJD";
  b["size"] = "480p";
  b["aspect_ratio"] = "16:9";
  return b;
}

/** The (field, type) of each error wanI2VBody reports for `body`. */
std::set<std::pair<std::string, std::string>> errorsOf(
    const Json::Value& body) {
  try {
    wanI2VBody(body);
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

using Errors = std::set<std::pair<std::string, std::string>>;

}  // namespace

TEST(WanGenerations, ClientBodyBecomesAnI2VBody) {
  const Json::Value out = wanI2VBody(clientBody());
  EXPECT_EQ(out["prompt"].asString(), "a red fox running through snow");
  EXPECT_EQ(out["negative_prompt"].asString(),
            "blurry, low quality, distorted");
  EXPECT_EQ(out["seed"].asInt(), 42);
  // The model's reference step count: the generations API has no `steps`.
  EXPECT_EQ(out["num_inference_steps"].asInt(), 40);
  EXPECT_EQ(out["width"].asInt(), 832);
  EXPECT_EQ(out["height"].asInt(), 480);
  EXPECT_EQ(out["num_frames"].asInt(), 81);
  EXPECT_EQ(out["fps"].asInt(), 16);
  EXPECT_TRUE(out["async"].asBool());
  ASSERT_EQ(out["image_prompts"].size(), 1u);
  // The data URI prefix is dropped: the video path takes bare base64.
  EXPECT_EQ(out["image_prompts"][0]["image"].asString(), "QUJD");
  EXPECT_EQ(out["image_prompts"][0]["frame_pos"].asInt(), 0);

  // The result is a request the video path accepts.
  EXPECT_NO_THROW(VideoGenerateRequest::fromJson(out, 1));
}

TEST(WanGenerations, DefaultsAndLastFrame) {
  Json::Value b = clientBody();
  b.removeMember("negative_prompt");
  b.removeMember("seed");
  b["last_frame"] = "data:image/png;base64,REVG";
  b["frames"] = 81;
  const Json::Value out = wanI2VBody(b);
  EXPECT_EQ(out["negative_prompt"].asString(),
            tt::domain::video::kWanNegativePrompt);
  // A request without a seed gets one, so its output can report it.
  ASSERT_TRUE(out["seed"].isIntegral());
  EXPECT_GE(out["seed"].asInt64(), 0);
  EXPECT_LE(out["seed"].asInt64(), kGenerationsSeedMax);
  ASSERT_EQ(out["image_prompts"].size(), 2u);
  EXPECT_EQ(out["image_prompts"][1]["image"].asString(), "REVG");
  EXPECT_EQ(out["image_prompts"][1]["frame_pos"].asInt(), 80);
  EXPECT_NO_THROW(VideoGenerateRequest::fromJson(out, 1));
}

TEST(WanGenerations, RefusesWhatPythonRefuses) {
  // The create-contract cases (test_module/load_param_tests/
  // wan_i2v_create_contract_test.py): each names its field.
  struct Case {
    const char* field;
    Json::Value value;  // null: the field is left out
    const char* type;
  };
  const Case cases[] = {
      {"prompt", Json::Value(), "missing"},
      {"prompt", "", "string_too_short"},
      {"first_frame", Json::Value(), "missing"},
      {"aspect_ratio", Json::Value(), "missing"},
      {"size", Json::Value(), "missing"},
      {"aspect_ratio", "4:3", "literal_error"},
      {"size", "1080p", "literal_error"},
      {"frames", 80, "greater_than_equal"},
      {"frames", 82, "less_than_equal"},
      {"seed", -1, "greater_than_equal"},
      {"seed", Json::Int64(kGenerationsSeedMax) + 1, "less_than_equal"},
      {"first_frame", "QUJD", "value_error"},
      {"last_frame", "QUJD", "value_error"},
      {"first_frame", "data:video/mp4;base64,QUJD", "value_error"},
      {"negative_prompt", 5, "string_type"},
      {"num_inference_steps", 40, "extra_forbidden"},
      {"guidance_scale", 5.0, "extra_forbidden"},
      {"image_prompts", Json::Value(Json::arrayValue), "extra_forbidden"},
  };
  for (const Case& c : cases) {
    Json::Value b = clientBody();
    if (c.value.isNull()) {
      b.removeMember(c.field);
    } else {
      b[c.field] = c.value;
    }
    EXPECT_EQ(errorsOf(b), (Errors{{c.field, c.type}})) << c.field;
  }

  // Every problem is reported, not just the first.
  Json::Value b = clientBody();
  b["aspect_ratio"] = "4:3";
  b["size"] = "1080p";
  EXPECT_EQ(errorsOf(b), (Errors{{"aspect_ratio", "literal_error"},
                                 {"size", "literal_error"}}));

  EXPECT_EQ(errorsOf(Json::Value(Json::arrayValue)),
            (Errors{{"", "dict_type"}}));
}

TEST(WanGenerations, AnInlineFrameOver30MBIs413) {
  Json::Value b = clientBody();
  b["last_frame"] = "data:image/png;base64," + std::string(40'000'004, 'A');
  try {
    wanI2VBody(b);
    FAIL() << "expected a 413";
  } catch (const MediaRequestError& e) {
    EXPECT_EQ(e.status(), 413);
  }
}

TEST(WanGenerations, AMediaUrlIsPassedOnForTheControllerToFetch) {
  Json::Value b = clientBody();
  b["first_frame"] = "https://cdn.example.com/a.png";
  b["last_frame"] = "https://cdn.example.com/b.png?X-Amz-Signature=a%2Fb";
  const Json::Value out = wanI2VBody(b);
  ASSERT_EQ(out["image_prompts"].size(), 2u);
  EXPECT_EQ(out["image_prompts"][0]["image"].asString(),
            "https://cdn.example.com/a.png");
  EXPECT_EQ(out["image_prompts"][1]["image"].asString(),
            "https://cdn.example.com/b.png?X-Amz-Signature=a%2Fb");
}

TEST(WanGenerations, OnlyTheServedSizeIsAccepted) {
  for (const auto& [size, ratio] :
       {std::pair<const char*, const char*>{"480p", "9:16"},
        {"720p", "16:9"},
        {"720p", "9:16"}}) {
    Json::Value b = clientBody();
    b["size"] = size;
    b["aspect_ratio"] = ratio;
    EXPECT_EQ(errorsOf(b), (Errors{{"size", "value_error"}}));
  }
}

TEST(WanGenerations, EverySizeTheMeshServesIsAccepted) {
  const std::vector<std::pair<int, int>> galaxy = {
      {1280, 720}, {720, 1280}, {832, 480}, {480, 832}};
  for (const auto& [size, ratio, width, height] :
       {std::tuple<const char*, const char*, int, int>{"480p", "16:9", 832,
                                                       480},
        {"480p", "9:16", 480, 832},
        {"720p", "16:9", 1280, 720},
        {"720p", "9:16", 720, 1280}}) {
    Json::Value b = clientBody();
    b["size"] = size;
    b["aspect_ratio"] = ratio;
    const Json::Value out = wanI2VBody(b, galaxy);
    EXPECT_EQ(out["width"].asInt(), width);
    EXPECT_EQ(out["height"].asInt(), height);
  }
  // tt-metal's message for a size the mesh does not build.
  try {
    wanI2VBody(clientBody(), {{1280, 720}, {720, 1280}});
    ADD_FAILURE() << "expected a refusal";
  } catch (const ValidationErrors& e) {
    EXPECT_EQ(e.detail()[0]["msg"].asString(),
              "unsupported size 832x480; this deployment serves "
              "[(1280, 720), (720, 1280)]");
  }
}

TEST(WanGenerations, SizeTable) {
  using tt::domain::video::wanSize;
  EXPECT_EQ(wanSize("480p", "16:9"), std::make_pair(832, 480));
  EXPECT_EQ(wanSize("480p", "9:16"), std::make_pair(480, 832));
  EXPECT_EQ(wanSize("720p", "16:9"), std::make_pair(1280, 720));
  EXPECT_EQ(wanSize("720p", "9:16"), std::make_pair(720, 1280));
  EXPECT_EQ(wanSize("1080p", "16:9"), std::make_pair(0, 0));
}

TEST(WanGenerations, JobShape) {
  tt::domain::video::VideoJob job;
  job.taskId = 7;
  job.uuid = "abc";
  job.model = "whatever";
  job.status = tt::domain::video::JobStatus::QUEUED;
  job.createdAt = 100;
  job.requestParameters["prompt"] = "p";
  job.requestParameters["seed"] = 42;
  job.requestParameters["width"] = 832;
  job.requestParameters["height"] = 480;

  Json::Value out = wanGenerationsJob(job.toPublicJson(), 86400);
  EXPECT_EQ(out["id"].asString(), "abc");
  EXPECT_EQ(out["model"].asString(), "wan-ai/wan2.2-i2v-a14b");
  EXPECT_EQ(out["status"].asString(), "queued");
  EXPECT_EQ(out["created_at"].asInt64(), 100);
  EXPECT_FALSE(out.isMember("outputs"));
  EXPECT_FALSE(out.isMember("completed_at"));
  EXPECT_FALSE(out.isMember("expires_at"));

  job.status = tt::domain::video::JobStatus::COMPLETED;
  job.completedAt = 160;
  out = wanGenerationsJob(job.toPublicJson(), 86400);
  EXPECT_EQ(out["status"].asString(), "completed");
  EXPECT_EQ(out["completed_at"].asInt64(), 160);
  EXPECT_EQ(out["expires_at"].asInt64(), 160 + 86400);
  ASSERT_EQ(out["outputs"].size(), 1u);
  const Json::Value& o = out["outputs"][0];
  // Relative to the base URL, as the Python server's, and what the client
  // fetches next.
  EXPECT_EQ(o["url"].asString(), "v1/jobs/abc/content/0");
  EXPECT_EQ(o["content_type"].asString(), "video/mp4");
  EXPECT_EQ(o["type"].asString(), "video");
  EXPECT_EQ(o["width"].asInt(), 832);
  EXPECT_EQ(o["height"].asInt(), 480);
  EXPECT_EQ(o["fps"].asInt(), 16);
  EXPECT_EQ(o["num_frames"].asInt(), 81);
  EXPECT_EQ(o["seed"].asInt(), 42);
  EXPECT_NEAR(o["duration"].asDouble(), 81.0 / 16, 1e-9);
  EXPECT_TRUE(o.isMember("audio") && o["audio"].isNull());
  // A published output keeps its expiry and uses the presigned store URL.
  const auto published = wanGenerationsJob(job.toPublicJson(), 86400,
                                           "https://s/o?X-Amz-Signature=x");
  EXPECT_EQ(published["outputs"][0]["url"].asString(),
            "https://s/o?X-Amz-Signature=x");
  EXPECT_EQ(published["expires_at"].asInt64(), 160 + 86400);

  job.status = tt::domain::video::JobStatus::FAILED;
  job.errorCode = "processing_error";
  job.errorMessage = "boom";
  out = wanGenerationsJob(job.toPublicJson(), 86400);
  EXPECT_EQ(out["status"].asString(), "failed");
  EXPECT_EQ(out["error"]["code"].asString(), "processing_error");
  EXPECT_FALSE(out.isMember("outputs"));
}
