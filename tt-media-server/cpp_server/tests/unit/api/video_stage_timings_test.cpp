// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "domain/video/video_stage_timings.hpp"

#include <gtest/gtest.h>
#include <json/json.h>

#include <cmath>
#include <limits>
#include <optional>

#include "domain/video/video_response.hpp"

using tt::domain::video::VideoResponse;
using tt::domain::video::VideoStageTimings;

namespace {

VideoStageTimings sample() {
  VideoStageTimings timings;
  timings.denoiseSeconds = 70.5;
  timings.vaeSeconds = 3.25;
  timings.device = "0,1,2,3";
  timings.resolution = "832x480";
  return timings;
}

}  // namespace

TEST(VideoStageTimings, SurvivesTheTripFromWorkerToServer) {
  const auto back = VideoStageTimings::fromJson(sample().toJson());
  ASSERT_TRUE(back.has_value());
  EXPECT_DOUBLE_EQ(*back->denoiseSeconds, 70.5);
  EXPECT_DOUBLE_EQ(*back->vaeSeconds, 3.25);
  EXPECT_EQ(back->device, "0,1,2,3");
  EXPECT_EQ(back->resolution, "832x480");
}

TEST(VideoStageTimings, OneStageIsEnough) {
  VideoStageTimings timings = sample();
  timings.vaeSeconds.reset();  // a decode that never closed is not reported
  const auto back = VideoStageTimings::fromJson(timings.toJson());
  ASSERT_TRUE(back.has_value());
  EXPECT_TRUE(back->denoiseSeconds.has_value());
  EXPECT_FALSE(back->vaeSeconds.has_value());
}

TEST(VideoStageTimings, NothingTimedGivesNothing) {
  VideoStageTimings timings;
  timings.device = "0";
  EXPECT_FALSE(timings.any());
  EXPECT_FALSE(VideoStageTimings::fromJson(timings.toJson()).has_value());
  EXPECT_FALSE(VideoStageTimings::fromJson(Json::Value()).has_value());
  EXPECT_FALSE(VideoStageTimings::fromJson(Json::Value("text")).has_value());
}

TEST(VideoStageTimings, ANegativeTimeIsNotASample) {
  Json::Value json = sample().toJson();
  json["denoise_seconds"] = -1.0;
  const auto back = VideoStageTimings::fromJson(json);
  ASSERT_TRUE(back.has_value());
  EXPECT_FALSE(back->denoiseSeconds.has_value());
  EXPECT_TRUE(back->vaeSeconds.has_value());
  json["vae_seconds"] = "slow";
  EXPECT_FALSE(VideoStageTimings::fromJson(json).has_value());
}

TEST(VideoStageTimings, MissingLabelsFallBackToUnknown) {
  Json::Value json(Json::objectValue);
  json["denoise_seconds"] = 1.5;
  const auto back = VideoStageTimings::fromJson(json);
  ASSERT_TRUE(back.has_value());
  EXPECT_EQ(back->device, "unknown");
  json["device_id"] = "";
  EXPECT_EQ(VideoStageTimings::fromJson(json)->device, "unknown");
  EXPECT_EQ(back->resolution, "unknown");
}

TEST(VideoStageTimings, ValidSecondsRejectsNonFiniteAndOutOfRange) {
  EXPECT_EQ(VideoStageTimings::validSeconds(2.5), 2.5);
  EXPECT_EQ(VideoStageTimings::validSeconds(0.0), 0.0);
  EXPECT_FALSE(VideoStageTimings::validSeconds(std::nullopt));
  EXPECT_FALSE(VideoStageTimings::validSeconds(-1.0));
  EXPECT_FALSE(VideoStageTimings::validSeconds(2e9));
  EXPECT_FALSE(VideoStageTimings::validSeconds(std::nan("")));
  EXPECT_FALSE(VideoStageTimings::validSeconds(
      std::numeric_limits<double>::infinity()));
}

TEST(VideoStageTimings, ResolutionLabelIsWidthByHeight) {
  EXPECT_EQ(VideoStageTimings::formatResolution(832, 480), "832x480");
  EXPECT_EQ(VideoStageTimings::formatResolution(1280, 720), "1280x720");
  EXPECT_EQ(VideoStageTimings::formatResolution(0, 480), "unknown");
  EXPECT_EQ(VideoStageTimings::formatResolution(832, -1), "unknown");
}

TEST(VideoStageTimings, TheResponseJsonCarriesThemOnlyWhenTimed) {
  VideoResponse response(7);
  response.videoPath = "/tmp/out.mp4";
  EXPECT_FALSE(response.toOpenaiJson().isMember("stages"));
  response.stages = sample();
  const Json::Value json = response.toOpenaiJson();
  ASSERT_TRUE(json.isMember("stages"));
  EXPECT_DOUBLE_EQ(json["stages"]["denoise_seconds"].asDouble(), 70.5);
  EXPECT_EQ(json["stages"]["resolution"].asString(), "832x480");
}
