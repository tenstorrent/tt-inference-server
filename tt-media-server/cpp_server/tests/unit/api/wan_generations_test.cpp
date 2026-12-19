// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "domain/video/wan_generations.hpp"

#include <gtest/gtest.h>
#include <json/json.h>

#include <string>

#include "domain/video/video_job.hpp"
#include "domain/video_generate_request.hpp"

using tt::domain::VideoGenerateRequest;
using tt::domain::video::MediaRequestError;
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

void expectRefused(const Json::Value& body, int status,
                   const std::string& message) {
  try {
    wanI2VBody(body);
    FAIL() << "expected a refusal: " << message;
  } catch (const MediaRequestError& e) {
    EXPECT_EQ(e.status(), status);
    EXPECT_EQ(std::string(e.what()), message);
  }
}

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
  EXPECT_FALSE(out.isMember("seed"));
  ASSERT_EQ(out["image_prompts"].size(), 2u);
  EXPECT_EQ(out["image_prompts"][1]["image"].asString(), "REVG");
  EXPECT_EQ(out["image_prompts"][1]["frame_pos"].asInt(), 80);
  EXPECT_NO_THROW(VideoGenerateRequest::fromJson(out, 1));
}

TEST(WanGenerations, RefusesWhatPythonRefuses) {
  Json::Value b = clientBody();
  b["steps"] = 20;
  expectRefused(b, 422, "Extra inputs are not permitted: steps");

  b = clientBody();
  b.removeMember("first_frame");
  expectRefused(b, 422, "Field required: first_frame");

  b = clientBody();
  b.removeMember("size");
  expectRefused(b, 422, "Field required: size");

  b = clientBody();
  b["aspect_ratio"] = "4:3";
  expectRefused(b, 422, "aspect_ratio must be '16:9' or '9:16'");

  b = clientBody();
  b["frames"] = 49;
  expectRefused(b, 422, "frames must be 81 for now");

  b = clientBody();
  b["first_frame"] = "QUJD";
  expectRefused(b, 422,
                "first_frame must be a data URI (data:image/...;base64,)");

  b = clientBody();
  b["prompt"] = "";
  expectRefused(b, 422, "prompt must not be empty");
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
    expectRefused(b, 422,
                  "This deployment serves only size=480p with "
                  "aspect_ratio=16:9 (832x480)");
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

  Json::Value out = wanGenerationsJob(job.toPublicJson());
  EXPECT_EQ(out["id"].asString(), "abc");
  EXPECT_EQ(out["model"].asString(), "wan-ai/wan2.2-i2v-a14b");
  EXPECT_EQ(out["status"].asString(), "queued");
  EXPECT_EQ(out["created_at"].asInt64(), 100);
  EXPECT_FALSE(out.isMember("outputs"));
  EXPECT_FALSE(out.isMember("completed_at"));

  job.status = tt::domain::video::JobStatus::COMPLETED;
  job.completedAt = 160;
  out = wanGenerationsJob(job.toPublicJson());
  EXPECT_EQ(out["status"].asString(), "completed");
  EXPECT_EQ(out["completed_at"].asInt64(), 160);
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
  // A published output: the presigned store URL instead.
  EXPECT_EQ(
      wanGenerationsJob(job.toPublicJson(),
                        "https://s/o?X-Amz-Signature=x")["outputs"][0]["url"]
          .asString(),
      "https://s/o?X-Amz-Signature=x");

  job.status = tt::domain::video::JobStatus::FAILED;
  job.errorCode = "processing_error";
  job.errorMessage = "boom";
  out = wanGenerationsJob(job.toPublicJson());
  EXPECT_EQ(out["status"].asString(), "failed");
  EXPECT_EQ(out["error"]["code"].asString(), "processing_error");
  EXPECT_FALSE(out.isMember("outputs"));
}
