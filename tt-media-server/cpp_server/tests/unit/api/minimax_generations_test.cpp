// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "domain/video/minimax_generations.hpp"

#include <gtest/gtest.h>
#include <json/json.h>

#include <cstdlib>
#include <string>

#include "domain/video/video_job.hpp"
#include "domain/video_generate_request.hpp"

using tt::domain::VideoGenerateRequest;
using tt::domain::video::MediaRequestError;
using tt::domain::video::miniMaxFl2vaBody;
using tt::domain::video::miniMaxGenerationsJob;
using tt::domain::video::miniMaxModelId;
using tt::domain::video::miniMaxRef2vaBody;

namespace {

// What the Python benchmark sends for MiniMax-H3 Ref2VA
// (test_module/_test_common/video_generation_routing.py).
Json::Value clientBody() {
  Json::Value b;
  b["prompt"] = "a red fox running through snow";
  b["duration"] = 5;
  b["seed"] = 0;
  b["aspect_ratio"] = "16:9";
  b["images"].append("data:image/jpeg;base64,QUJD");
  return b;
}

void expectRefused(const Json::Value& body, int status,
                   const std::string& message) {
  try {
    miniMaxRef2vaBody(body);
    FAIL() << "expected a refusal: " << message;
  } catch (const MediaRequestError& e) {
    EXPECT_EQ(e.status(), status);
    EXPECT_NE(std::string(e.what()).find(message), std::string::npos)
        << e.what();
  }
}

}  // namespace

TEST(MiniMaxGenerations, ClientBodyBecomesARef2vaBody) {
  const Json::Value out = miniMaxRef2vaBody(clientBody());
  EXPECT_EQ(out["prompt"].asString(), "a red fox running through snow");
  EXPECT_EQ(out["duration"].asInt(), 5);
  EXPECT_EQ(out["seed"].asInt(), 0);
  EXPECT_EQ(out["aspect_ratio"].asString(), "16:9");
  EXPECT_TRUE(out["async"].asBool());
  ASSERT_EQ(out["references"]["images"].size(), 1u);
  // The data URI's prefix is gone: the Ref2VA route takes bare base64.
  EXPECT_EQ(out["references"]["images"][0]["b64"].asString(), "QUJD");
  EXPECT_FALSE(out["references"]["images"][0].isMember("url"));
  // The Ref2VA route accepts what the generations route sends.
  EXPECT_NO_THROW(VideoGenerateRequest::fromJson(out, 1));
}

TEST(MiniMaxGenerations, AUrlStaysAUrlForTheFetchPolicy) {
  Json::Value b = clientBody();
  b["images"][0] = "https://example.com/a.jpg";
  const Json::Value out = miniMaxRef2vaBody(b);
  EXPECT_EQ(out["references"]["images"][0]["url"].asString(),
            "https://example.com/a.jpg");
  EXPECT_FALSE(out["references"]["images"][0].isMember("b64"));
}

TEST(MiniMaxGenerations, VideosAndAudiosAreCarried) {
  Json::Value b = clientBody();
  b["videos"].append("data:video/mp4;base64,VklE");
  b["audios"].append("data:audio/wav;base64,QVVE");
  const Json::Value out = miniMaxRef2vaBody(b);
  EXPECT_EQ(out["references"]["videos"][0]["b64"].asString(), "VklE");
  EXPECT_EQ(out["references"]["audios"][0]["b64"].asString(), "QVVE");
}

TEST(MiniMaxGenerations, RefusesWhatPythonRefuses) {
  Json::Value extra = clientBody();
  extra["first_frame"] = "data:image/jpeg;base64,QUJD";
  expectRefused(extra, 422, "Extra inputs are not permitted: first_frame");

  Json::Value noPrompt = clientBody();
  noPrompt.removeMember("prompt");
  expectRefused(noPrompt, 422, "prompt");

  Json::Value badMedia = clientBody();
  badMedia["images"][0] = "not-a-data-uri";
  expectRefused(badMedia, 422, "URL or a data URI");

  Json::Value notList = clientBody();
  notList["images"] = "data:image/jpeg;base64,QUJD";
  expectRefused(notList, 422, "images must be a list");

  Json::Value badDuration = clientBody();
  badDuration["duration"] = "five";
  expectRefused(badDuration, 422, "duration");

  expectRefused(Json::Value("x"), 422, "Invalid JSON body");
}

TEST(MiniMaxGenerations, NoReferencesIsLeftToTheRef2vaCheck) {
  Json::Value b = clientBody();
  b.removeMember("images");
  const Json::Value out = miniMaxRef2vaBody(b);
  EXPECT_TRUE(out["references"].empty());
  // The Ref2VA route's own rule: at least one reference.
  EXPECT_THROW(VideoGenerateRequest::fromJson(out, 1), std::invalid_argument);
}

TEST(MiniMaxGenerations, ModelIdFollowsTheServedRunner) {
  setenv("MODEL_RUNNER", "tt-minimax-h3-ref2va-lightx2v", 1);
  EXPECT_EQ(miniMaxModelId(), "lightx2v/minimax-h3-ref2va-lightx2v");
  setenv("MODEL_RUNNER", "tt-minimax-h3-ref2va", 1);
  EXPECT_EQ(miniMaxModelId(), "minimaxai/minimax-h3-ref2va");
  unsetenv("MODEL_RUNNER");
}

TEST(MiniMaxGenerations, JobShape) {
  setenv("MODEL_RUNNER", "tt-minimax-h3-ref2va-lightx2v", 1);
  tt::domain::video::VideoJob job;
  job.taskId = 7;
  job.uuid = "abc";
  job.model = "whatever";
  job.status = tt::domain::video::JobStatus::QUEUED;
  job.createdAt = 100;
  job.requestParameters["prompt"] = "p";
  job.requestParameters["seed"] = 0;
  job.requestParameters["duration"] = 5;

  Json::Value out = miniMaxGenerationsJob(job.toPublicJson());
  EXPECT_EQ(out["id"].asString(), "abc");
  EXPECT_EQ(out["model"].asString(), "lightx2v/minimax-h3-ref2va-lightx2v");
  EXPECT_EQ(out["status"].asString(), "queued");
  EXPECT_FALSE(out.isMember("outputs"));

  job.status = tt::domain::video::JobStatus::COMPLETED;
  job.completedAt = 160;
  out = miniMaxGenerationsJob(job.toPublicJson());
  ASSERT_EQ(out["outputs"].size(), 1u);
  const Json::Value& o = out["outputs"][0];
  EXPECT_EQ(o["url"].asString(), "v1/jobs/abc/content/0");
  EXPECT_EQ(o["content_type"].asString(), "video/mp4");
  EXPECT_EQ(o["type"].asString(), "video");
  EXPECT_EQ(o["seed"].asInt(), 0);
  EXPECT_EQ(o["duration"].asInt(), 5);
  EXPECT_EQ(miniMaxGenerationsJob(job.toPublicJson(),
                                  "https://s/o")["outputs"][0]["url"]
                .asString(),
            "https://s/o");
  unsetenv("MODEL_RUNNER");
}

TEST(MiniMaxGenerations, OnlyTheServedSizeTierIsAccepted) {
  Json::Value b = clientBody();
  b["size"] = "768p";
  EXPECT_NO_THROW(miniMaxRef2vaBody(b));
  b["size"] = "480p";
  expectRefused(b, 422, "size must be '768p'");
  b["size"] = 768;
  expectRefused(b, 422, "size must be '768p'");
}

// -- FL2VA -----------------------------------------------------------------

namespace {

Json::Value fl2vaBody() {
  Json::Value b;
  b["prompt"] = "a flower opening";
  b["duration"] = 5;
  return b;
}

void expectFl2vaRefused(const Json::Value& body, const std::string& part) {
  try {
    miniMaxFl2vaBody(body);
    FAIL() << "expected a refusal containing: " << part;
  } catch (const MediaRequestError& e) {
    EXPECT_EQ(e.status(), 422);
    EXPECT_NE(std::string(e.what()).find(part), std::string::npos) << e.what();
  }
}

}  // namespace

TEST(MiniMaxFl2va, KeyframesBecomeImagePromptsAtPositionZeroAndMinusOne) {
  Json::Value b = fl2vaBody();
  b["first_frame"] = "data:image/png;base64,QUJD";
  b["last_frame"] = "https://example.com/last.png";
  const Json::Value out = miniMaxFl2vaBody(b);
  ASSERT_EQ(out["image_prompts"].size(), 2u);
  EXPECT_EQ(out["image_prompts"][0]["image"].asString(), "QUJD");
  EXPECT_EQ(out["image_prompts"][0]["frame_pos"].asInt(), 0);
  EXPECT_EQ(out["image_prompts"][1]["image"].asString(),
            "https://example.com/last.png");
  EXPECT_EQ(out["image_prompts"][1]["frame_pos"].asInt(), -1);
  EXPECT_FALSE(out.isMember("aspect_ratio"));  // adaptive: the frame decides
  EXPECT_TRUE(out["async"].asBool());
}

TEST(MiniMaxFl2va, LastFrameAloneIsAllowed) {
  Json::Value b = fl2vaBody();
  b["last_frame"] = "data:image/png;base64,QUJD";
  const Json::Value out = miniMaxFl2vaBody(b);
  ASSERT_EQ(out["image_prompts"].size(), 1u);
  EXPECT_EQ(out["image_prompts"][0]["frame_pos"].asInt(), -1);
}

TEST(MiniMaxFl2va, TextOnlyKeepsTheRatioAndHasNoImagePrompts) {
  Json::Value b = fl2vaBody();
  b["aspect_ratio"] = "9:16";
  b["seed"] = 3;
  const Json::Value out = miniMaxFl2vaBody(b);
  EXPECT_FALSE(out.isMember("image_prompts"));
  EXPECT_EQ(out["aspect_ratio"].asString(), "9:16");
  EXPECT_EQ(out["seed"].asInt(), 3);
  EXPECT_EQ(out["duration"].asInt(), 5);
}

TEST(MiniMaxFl2va, ARequestWithoutASeedGetsARandomOne) {
  Json::Value b = fl2vaBody();
  b.removeMember("seed");
  const Json::Value out = miniMaxFl2vaBody(b);
  ASSERT_TRUE(out["seed"].isIntegral());
  EXPECT_GE(out["seed"].asInt64(), 0);
  EXPECT_LE(out["seed"].asInt64(), 2147483647);
}

TEST(MiniMaxFl2va, TheRatioMustFitTheFrames) {
  Json::Value withFrame = fl2vaBody();
  withFrame["first_frame"] = "data:image/png;base64,QUJD";
  withFrame["aspect_ratio"] = "16:9";
  expectFl2vaRefused(withFrame, "'adaptive'");
  withFrame["aspect_ratio"] = "adaptive";
  EXPECT_NO_THROW(miniMaxFl2vaBody(withFrame));

  Json::Value textOnly = fl2vaBody();
  textOnly["aspect_ratio"] = "adaptive";
  expectFl2vaRefused(textOnly, "needs first_frame or last_frame");
}

TEST(MiniMaxFl2va, BadFieldsAreRefusedLikeInPython) {
  Json::Value b = fl2vaBody();
  b["images"].append("data:image/png;base64,QUJD");  // a Ref2VA field
  expectFl2vaRefused(b, "Extra inputs are not permitted: images");

  Json::Value noPrompt(Json::objectValue);
  expectFl2vaRefused(noPrompt, "prompt");

  Json::Value badFrame = fl2vaBody();
  badFrame["first_frame"] = "not a data uri";
  expectFl2vaRefused(badFrame, "first_frame");

  Json::Value badDuration = fl2vaBody();
  badDuration["duration"] = "five";
  expectFl2vaRefused(badDuration, "duration");
}

TEST(MiniMaxFl2va, JobModelIdFollowsTheRunner) {
  setenv("MODEL_RUNNER", "tt-minimax-h3-fl2va", 1);
  EXPECT_EQ(miniMaxModelId(), "minimaxai/minimax-h3-fl2va");
  setenv("MODEL_RUNNER", "tt-minimax-h3-fl2va-lightx2v", 1);
  EXPECT_EQ(miniMaxModelId(), "lightx2v/minimax-h3-fl2va-lightx2v");
  unsetenv("MODEL_RUNNER");
}

TEST(MiniMaxFl2va, OnlyTheServedSizeTierIsAccepted) {
  Json::Value b = fl2vaBody();
  b["size"] = "768p";
  EXPECT_NO_THROW(miniMaxFl2vaBody(b));
  b["size"] = "1080p";
  expectFl2vaRefused(b, "size must be '768p'");
}
