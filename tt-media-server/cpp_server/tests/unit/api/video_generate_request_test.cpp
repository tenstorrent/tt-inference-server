// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "domain/video_generate_request.hpp"

#include <gtest/gtest.h>
#include <json/json.h>

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "domain/video/h3_admission.hpp"
#include "domain/video/ordered_json.hpp"
#include "domain/video/video_deployment.hpp"
#include "domain/video/video_job.hpp"
#include "domain/video/video_media.hpp"
#include "domain/video/video_mode.hpp"
#include "domain/video/video_response.hpp"

using tt::domain::VideoGenerateRequest;
using tt::domain::video::VideoResponse;

namespace {

constexpr uint32_t TEST_TASK_ID = 7;

Json::Value promptJson(const std::string& prompt = "a mountain stream") {
  Json::Value json;
  json["prompt"] = prompt;
  return json;
}

void expectReject(const Json::Value& json, const char* message) {
  try {
    VideoGenerateRequest::fromJson(json, TEST_TASK_ID);
    FAIL() << "expected reject: " << message;
  } catch (const std::invalid_argument& e) {
    EXPECT_EQ(std::string(e.what()), message);
  }
}

}  // namespace

TEST(VideoGenerateRequestParseTest, MinimalJsonLeavesShapeUnset) {
  auto req = VideoGenerateRequest::fromJson(promptJson(), TEST_TASK_ID);

  EXPECT_EQ(req.task_id, TEST_TASK_ID);
  EXPECT_EQ(req.prompt, "a mountain stream");
  EXPECT_FALSE(req.negativePrompt.has_value());
  // Python resolves missing steps to the default (20).
  ASSERT_TRUE(req.numInferenceSteps.has_value());
  EXPECT_EQ(*req.numInferenceSteps, 20);
  EXPECT_FALSE(req.seed.has_value());
  EXPECT_FALSE(req.aspectRatio.has_value());
  EXPECT_FALSE(req.height.has_value());
  EXPECT_FALSE(req.width.has_value());
  EXPECT_FALSE(req.fps.has_value());
  EXPECT_FALSE(req.duration.has_value());
  EXPECT_FALSE(req.numFrames.has_value());
}

TEST(VideoGenerateRequestParseTest, ExplicitNullStaysUnset) {
  auto json = promptJson();
  json["seed"] = Json::Value::null;
  json["num_inference_steps"] = Json::Value::null;
  json["height"] = Json::Value::null;

  auto req = VideoGenerateRequest::fromJson(json, TEST_TASK_ID);

  EXPECT_FALSE(req.seed.has_value());
  ASSERT_TRUE(req.numInferenceSteps.has_value());
  EXPECT_EQ(*req.numInferenceSteps, 20);
  EXPECT_FALSE(req.height.has_value());
}

TEST(VideoGenerateRequestParseTest, ExplicitFieldsRoundTrip) {
  auto json = promptJson("flowing water");
  json["negative_prompt"] = "blurry";
  json["num_inference_steps"] = 20;
  json["seed"] = 42;
  json["aspect_ratio"] = "16:9";
  json["height"] = 480;
  json["width"] = 832;
  json["fps"] = 16.0;
  json["duration"] = 5.0;
  json["num_frames"] = 81;

  auto req = VideoGenerateRequest::fromJson(json, TEST_TASK_ID);
  auto again = VideoGenerateRequest::fromJson(req.toJson(), TEST_TASK_ID);

  EXPECT_EQ(again.prompt, "flowing water");
  ASSERT_TRUE(again.negativePrompt.has_value());
  EXPECT_EQ(*again.negativePrompt, "blurry");
  ASSERT_TRUE(again.numInferenceSteps.has_value());
  EXPECT_EQ(*again.numInferenceSteps, 20);
  ASSERT_TRUE(again.seed.has_value());
  EXPECT_EQ(*again.seed, 42);
  ASSERT_TRUE(again.aspectRatio.has_value());
  EXPECT_EQ(*again.aspectRatio, "16:9");
  ASSERT_TRUE(again.height.has_value());
  EXPECT_EQ(*again.height, 480);
  ASSERT_TRUE(again.width.has_value());
  EXPECT_EQ(*again.width, 832);
  ASSERT_TRUE(again.fps.has_value());
  EXPECT_FLOAT_EQ(*again.fps, 16.0F);
  ASSERT_TRUE(again.duration.has_value());
  EXPECT_FLOAT_EQ(*again.duration, 5.0F);
  ASSERT_TRUE(again.numFrames.has_value());
  EXPECT_EQ(*again.numFrames, 81);
}

TEST(VideoGenerateRequestParseTest, MissingOrBlankPromptIsRejected) {
  expectReject(Json::Value(Json::objectValue),
               "Missing required field: prompt");
  expectReject(promptJson("   "), "prompt must not be empty");
  expectReject(promptJson("\t\n\r"), "prompt must not be empty");
}

TEST(VideoGenerateRequestParseTest, StepBoundsAreAccepted) {
  for (int steps : {4, 50}) {
    auto json = promptJson();
    json["num_inference_steps"] = steps;
    auto req = VideoGenerateRequest::fromJson(json, TEST_TASK_ID);
    EXPECT_EQ(*req.numInferenceSteps, steps);
  }
}

TEST(VideoGenerateRequestParseTest, NonPositiveShapeIsRejected) {
  auto rejectField = [](const char* key, const Json::Value& value,
                        const char* message) {
    auto json = promptJson();
    json[key] = value;
    expectReject(json, message);
  };

  const char* stepsMsg = "num_inference_steps must be between 4 and 50";
  rejectField("num_inference_steps", 0, stepsMsg);
  rejectField("num_inference_steps", -3, stepsMsg);
  rejectField("num_inference_steps", 3, stepsMsg);
  rejectField("num_inference_steps", 51, stepsMsg);
  rejectField("height", 0, "height must be positive");
  rejectField("width", -1, "width must be positive");
  rejectField("fps", 0.0, "fps must be positive");
  rejectField("duration", -2.0, "duration must be positive");
  rejectField("num_frames", 0, "num_frames must be positive");
  rejectField("num_frames", -1, "num_frames must be positive");
  rejectField("aspect_ratio", "", "aspect_ratio must not be empty");
}

TEST(VideoGenerateRequestParseTest, WrongTypesAreRejected) {
  auto json = promptJson();
  json["prompt"] = 1;
  expectReject(json, "prompt must be a string");

  json = promptJson();
  json["height"] = "480";
  expectReject(json, "height must be an integer");

  json = promptJson();
  json["fps"] = "fast";
  expectReject(json, "fps must be a number");

  json = promptJson();
  json["seed"] = "one";
  expectReject(json, "seed must be an integer");
}

TEST(VideoGenerateRequestParseTest, SeedZeroRoundTrips) {
  auto json = promptJson();
  json["seed"] = 0;

  auto req = VideoGenerateRequest::fromJson(json, TEST_TASK_ID);
  ASSERT_TRUE(req.seed.has_value());
  EXPECT_EQ(*req.seed, 0);

  auto again = VideoGenerateRequest::fromJson(req.toJson(), TEST_TASK_ID);
  ASSERT_TRUE(again.seed.has_value());
  EXPECT_EQ(*again.seed, 0);
}

TEST(VideoGenerateRequestParseTest,
     ExplicitNullOnEveryOptionalFieldStaysUnset) {
  auto json = promptJson();
  for (const char* key :
       {"negative_prompt", "num_inference_steps", "seed", "aspect_ratio",
        "height", "width", "fps", "duration", "num_frames"}) {
    json[key] = Json::Value::null;
  }

  auto req = VideoGenerateRequest::fromJson(json, TEST_TASK_ID);
  EXPECT_FALSE(req.negativePrompt.has_value());
  EXPECT_EQ(req.numInferenceSteps.value_or(0), 20);
  EXPECT_FALSE(req.seed.has_value());
  EXPECT_FALSE(req.aspectRatio.has_value());
  EXPECT_FALSE(req.height.has_value());
  EXPECT_FALSE(req.width.has_value());
  EXPECT_FALSE(req.fps.has_value());
  EXPECT_FALSE(req.duration.has_value());
  EXPECT_FALSE(req.numFrames.has_value());
}

TEST(VideoResponseJsonTest, OmitsGenerationTimeUnlessPositive) {
  VideoResponse response(TEST_TASK_ID);
  response.videoPath = "mock://video/7";

  auto json = response.toOpenaiJson();
  EXPECT_EQ(json["video_path"].asString(), "mock://video/7");
  EXPECT_FALSE(json.isMember("generation_time"));

  response.generationTimeSeconds = 0.016;
  json = response.toOpenaiJson();
  EXPECT_DOUBLE_EQ(json["generation_time"].asDouble(), 0.02);
}

TEST(VideoJobJson,
     RequestParametersHaveEveryPythonFieldWithNullsAndDefaultSteps) {
  using tt::domain::video::JobStatus;
  using tt::domain::video::VideoJob;

  VideoJob job;
  job.taskId = 1;
  job.model = "tt-wan2.2";
  job.status = JobStatus::COMPLETED;
  job.createdAt = 10;
  job.completedAt = 20;
  job.requestParameters["prompt"] = "a mountain stream";
  job.requestParameters["seed"] = 1;
  job.requestParameters["num_frames"] = 81;

  const Json::Value json = job.toPublicJson();
  EXPECT_EQ(json["id"].asString(), "1");
  EXPECT_EQ(json["job_type"].asString(), "video");
  EXPECT_EQ(json["status"].asString(), "completed");
  EXPECT_EQ(json["created_at"].asInt64(), 10);
  EXPECT_EQ(json["completed_at"].asInt64(), 20);
  EXPECT_FALSE(json.isMember("error"));

  const Json::Value& params = json["request_parameters"];
  EXPECT_EQ(params["prompt"].asString(), "a mountain stream");
  EXPECT_EQ(params["seed"].asInt(), 1);
  EXPECT_EQ(params["num_frames"].asInt(), 81);
  EXPECT_EQ(params["num_inference_steps"].asInt(),
            tt::domain::kDefaultVideoInferenceSteps);
  for (const char* unset : {"negative_prompt", "aspect_ratio", "height",
                            "width", "fps", "duration"}) {
    ASSERT_TRUE(params.isMember(unset)) << unset;
    EXPECT_TRUE(params[unset].isNull()) << unset;
  }
}

TEST(VideoModeTest, EnvDefaultsToAsyncAndRequestOverrides) {
  ::unsetenv("USE_ASYNC_VIDEO");
  Json::Value body(Json::objectValue);
  EXPECT_TRUE(tt::domain::video::videoRequestIsAsync("", body));

  body["async"] = false;
  EXPECT_FALSE(tt::domain::video::videoRequestIsAsync("", body));

  body["async"] = true;
  EXPECT_FALSE(tt::domain::video::videoRequestIsAsync("false", body));

  ::setenv("USE_ASYNC_VIDEO", "false", 1);
  body.removeMember("async");
  EXPECT_FALSE(tt::domain::video::videoRequestIsAsync("", body));
  EXPECT_TRUE(tt::domain::video::videoRequestIsAsync("true", body));
  ::unsetenv("USE_ASYNC_VIDEO");
}

TEST(VideoGenerateRequestParseTest, ImagePromptsPassThroughAndAreChecked) {
  Json::Value json = promptJson();
  Json::Value first;
  first["image"] = "aGVsbG8=";
  json["image_prompts"].append(first);
  Json::Value last;
  last["image"] = "d29ybGQ=";
  last["frame_pos"] = -1;
  json["image_prompts"].append(last);

  const auto req = VideoGenerateRequest::fromJson(json, TEST_TASK_ID);
  ASSERT_TRUE(req.imagePrompts.has_value());
  ASSERT_EQ(req.imagePrompts->size(), 2u);
  EXPECT_EQ((*req.imagePrompts)[0]["frame_pos"].asInt(), 0);
  EXPECT_EQ((*req.imagePrompts)[1]["image"].asString(), "d29ybGQ=");
  // The worker gets the images; the job record says nothing about them.
  EXPECT_EQ(req.toJson()["image_prompts"][1]["image"].asString(), "d29ybGQ=");
  EXPECT_FALSE(req.toJson(/*withMedia=*/false).isMember("image_prompts"));

  Json::Value duplicate = json;
  duplicate["image_prompts"][1]["frame_pos"] = 0;
  expectReject(
      duplicate,
      "duplicate frame_pos=0 in image_prompts; each image must target a "
      "distinct frame");
  Json::Value outOfRange = json;
  outOfRange["image_prompts"][1]["frame_pos"] = 81;
  expectReject(outOfRange, "image_prompts[].frame_pos must be in [-1, 81)");
  Json::Value empty = promptJson();
  empty["image_prompts"] = Json::arrayValue;
  expectReject(empty, "image_prompts must have 1 to 81 entries");
  Json::Value noImage = promptJson();
  noImage["image_prompts"].append(Json::objectValue);
  expectReject(noImage, "image_prompts[].image must not be empty");
}

TEST(VideoGenerateRequestParseTest, ReferencesTakeBase64Only) {
  Json::Value json = promptJson();
  Json::Value image;
  image["b64"] = "aGVsbG8=";
  json["references"]["images"].append(image);
  const auto req = VideoGenerateRequest::fromJson(json, TEST_TASK_ID);
  ASSERT_TRUE(req.references.has_value());
  EXPECT_EQ(req.toJson()["references"]["images"][0]["b64"].asString(),
            "aGVsbG8=");
  EXPECT_FALSE(req.toJson(false).isMember("references"));

  // A URL source is kept as it is (the controller fetches it before the job is
  // queued and puts the base64 in its place).
  Json::Value url = promptJson();
  url["references"]["videos"][0]["url"] = "https://example.com/a.mp4";
  url["references"]["videos"][0].removeMember("b64");
  const auto fromUrl = VideoGenerateRequest::fromJson(url, TEST_TASK_ID);
  EXPECT_EQ((*fromUrl.references)["videos"][0]["url"].asString(),
            "https://example.com/a.mp4");
  EXPECT_FALSE((*fromUrl.references)["videos"][0].isMember("b64"));
  // Python ignores a group it does not know, so a request with only that is
  // empty
  Json::Value unknown = promptJson();
  unknown["references"]["masks"] = Json::arrayValue;
  expectReject(unknown,
               "ref2va needs at least one reference; use a t2va call for "
               "text-only requests");
  Json::Value none = promptJson();
  none["references"] = Json::objectValue;
  expectReject(none,
               "ref2va needs at least one reference; use a t2va call for "
               "text-only requests");
  // exactly one of b64 and url, as in Python's MediaSource
  Json::Value both = promptJson();
  both["references"]["images"][0]["b64"] = "aGVsbG8=";
  both["references"]["images"][0]["url"] = "https://example.com/a.png";
  expectReject(both, "provide exactly one of b64 or url");
  Json::Value neither = promptJson();
  neither["references"]["images"][0] = Json::objectValue;
  expectReject(neither, "provide exactly one of b64 or url");
  // a group Python does not know is ignored next to a real one
  Json::Value extra = promptJson();
  extra["references"]["images"][0]["b64"] = "aGVsbG8=";
  extra["references"]["masks"][0]["b64"] = "aGVsbG8=";
  EXPECT_NO_THROW(VideoGenerateRequest::fromJson(extra, TEST_TASK_ID));
}

// ---- image-to-video and Ref2VA: routes, media rules
// ---------------------------

namespace media_test {

using namespace tt::domain::video;

std::string toBase64(const std::vector<uint8_t>& bytes) {
  static const char* alphabet =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  for (size_t i = 0; i < bytes.size(); i += 3) {
    const uint32_t chunk =
        (uint32_t(bytes[i]) << 16) |
        (i + 1 < bytes.size() ? uint32_t(bytes[i + 1]) << 8 : 0) |
        (i + 2 < bytes.size() ? uint32_t(bytes[i + 2]) : 0);
    out += alphabet[(chunk >> 18) & 63];
    out += alphabet[(chunk >> 12) & 63];
    out += i + 1 < bytes.size() ? alphabet[(chunk >> 6) & 63] : '=';
    out += i + 2 < bytes.size() ? alphabet[chunk & 63] : '=';
  }
  return out;
}

/** The first bytes of a PNG: signature and IHDR with the given size. */
std::vector<uint8_t> pngHeader(uint32_t width, uint32_t height) {
  std::vector<uint8_t> b = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A,
                            0,    0,   0,   13,  'I',  'H',  'D',  'R'};
  for (uint32_t v : {width, height}) {
    b.push_back(uint8_t(v >> 24));
    b.push_back(uint8_t(v >> 16));
    b.push_back(uint8_t(v >> 8));
    b.push_back(uint8_t(v));
  }
  b.insert(b.end(), {8, 2, 0, 0, 0});
  return b;
}

Json::Value requestWithPrompts(
    const std::vector<std::pair<std::string, int>>& list) {
  Json::Value json;
  json["prompt"] = "a stream";
  for (const auto& [image, framePos] : list) {
    Json::Value entry;
    entry["image"] = image;
    entry["frame_pos"] = framePos;
    json["image_prompts"].append(entry);
  }
  return json;
}

int statusOf(const VideoGenerateRequest& request, VideoDeployment d,
             std::string* message = nullptr) {
  try {
    checkRequestMedia(request, d);
  } catch (const MediaRequestError& e) {
    if (message != nullptr) *message = e.what();
    return e.status();
  }
  return 0;
}

}  // namespace media_test

TEST(VideoDeploymentTest, RunnerNamesAreClassifiedLikePython) {
  using namespace tt::domain::video;
  EXPECT_EQ(classifyVideoRunner("tt-wan2.2"), VideoDeployment::Text);
  EXPECT_EQ(classifyVideoRunner(""), VideoDeployment::Text);
  EXPECT_EQ(classifyVideoRunner("tt-wan2.2-i2v"), VideoDeployment::ImageOnly);
  EXPECT_EQ(classifyVideoRunner("TT-WAN2.2-I2V"), VideoDeployment::ImageOnly);
  for (const char* name : {"tt-wan2.2-i2v-anisora", "tt-wan2.2-i2v-distill",
                           "tt-wan2.2-i2v-lora", "tt-wan2.2-i2v-lightning"}) {
    EXPECT_EQ(classifyVideoRunner(name), VideoDeployment::ImageOnly) << name;
  }
  EXPECT_EQ(classifyVideoRunner("TT-WAN2.2-I2V-LIGHTNING"),
            VideoDeployment::ImageOnly);
  EXPECT_EQ(classifyVideoRunner("tt-wan2.2-t2v-prodia"), VideoDeployment::Text);
  EXPECT_EQ(classifyVideoRunner("tt-minimax-h3-fl2va"), VideoDeployment::Fl2va);
  EXPECT_EQ(classifyVideoRunner("tt-minimax-h3-ref2va-lightx2v"),
            VideoDeployment::Ref2va);
  EXPECT_EQ(classifyVideoRunner("tt-minimax-h3-fl2va-hyperflow"),
            VideoDeployment::Fl2va);
  EXPECT_EQ(classifyVideoRunner("tt-minimax-h3-ref2va-hyperflow"),
            VideoDeployment::Ref2va);
  EXPECT_EQ(classifyVideoRunner("tt-minimax-h3-ref2va-fasth3-omni"),
            VideoDeployment::Ref2va);
  EXPECT_EQ(classifyVideoRunner("tt-minimax-h3-t2va-fasth3"),
            VideoDeployment::H3Text);
}

TEST(VideoDeploymentTest, RoutesAreRefusedWherePythonRefusesThem) {
  using namespace tt::domain::video;
  // text-only route
  EXPECT_FALSE(routeRefusal(VideoRoute::Text, VideoDeployment::Text));
  EXPECT_FALSE(routeRefusal(VideoRoute::Text, VideoDeployment::Fl2va));
  EXPECT_TRUE(routeRefusal(VideoRoute::Text, VideoDeployment::ImageOnly));
  EXPECT_TRUE(routeRefusal(VideoRoute::Text, VideoDeployment::Ref2va));
  // i2v route: allowed on Wan (also the T2V runner, which ignores the image)
  EXPECT_FALSE(routeRefusal(VideoRoute::I2V, VideoDeployment::Text));
  EXPECT_FALSE(routeRefusal(VideoRoute::I2V, VideoDeployment::ImageOnly));
  EXPECT_FALSE(routeRefusal(VideoRoute::I2V, VideoDeployment::Fl2va));
  EXPECT_TRUE(routeRefusal(VideoRoute::I2V, VideoDeployment::Ref2va));
  EXPECT_TRUE(routeRefusal(VideoRoute::I2V, VideoDeployment::H3Text));
  // ref2va route: only on a Ref2VA deployment
  EXPECT_FALSE(routeRefusal(VideoRoute::Ref2va, VideoDeployment::Ref2va));
  EXPECT_TRUE(routeRefusal(VideoRoute::Ref2va, VideoDeployment::Text));
  EXPECT_TRUE(routeRefusal(VideoRoute::Ref2va, VideoDeployment::ImageOnly));
  EXPECT_NE(routeRefusal(VideoRoute::Text, VideoDeployment::ImageOnly)
                ->find("/generations/i2v"),
            std::string::npos);
}

TEST(VideoMediaTest, Base64DecodeAcceptsLineBreaksAndRejectsGarbage) {
  using namespace tt::domain::video;
  const auto ok = base64Decode("aGVs\nbG8=");
  ASSERT_TRUE(ok.has_value());
  EXPECT_EQ(std::string(ok->begin(), ok->end()), "hello");
  EXPECT_FALSE(base64Decode("").has_value());
  EXPECT_FALSE(base64Decode("aGVs*G8=").has_value());
  EXPECT_FALSE(base64Decode("aGVs=bG8").has_value());   // data after padding
  EXPECT_FALSE(base64Decode("aGVsb").has_value());      // 1 symbol over a group
  EXPECT_FALSE(base64Decode("aGVsbG8==").has_value());  // padding does not fit
}

TEST(VideoMediaTest, ImageSizeIsReadFromThePngJpegWebpHeaders) {
  using namespace tt::domain::video;
  auto png = imageSize(media_test::pngHeader(832, 480));
  ASSERT_TRUE(png.has_value());
  EXPECT_EQ(*png, std::make_pair(832, 480));

  // SOI, an APP0 segment, then SOF0 with height 6 and width 10
  std::vector<uint8_t> jpeg = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x4A,
                               0x46, 0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00,
                               0x06, 0x00, 0x0A, 0x03, 0x01, 0x22, 0x00};
  auto j = imageSize(jpeg);
  ASSERT_TRUE(j.has_value());
  EXPECT_EQ(*j, std::make_pair(10, 6));

  // A real lossy WebP of 12x8 (VP8 chunk) written by PIL.
  const auto webp = base64Decode(
      "UklGRjoAAABXRUJQVlA4IC4AAACwAQCdASoMAAgAAUAmJaACdLoABDAAAP7x3I/4DdfFtMv/"
      "vYL/3YL/3YL/WwAA");
  ASSERT_TRUE(webp.has_value());
  auto w = imageSize(*webp);
  ASSERT_TRUE(w.has_value());
  EXPECT_EQ(*w, std::make_pair(12, 8));

  // VP8X (extended) header: canvas size minus one in 24 bits
  std::vector<uint8_t> vp8x = {
      'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E',  'B',  'P',  'V',  'P',  '8',
      'X', 10,  0,   0,   0, 0, 0, 0, 0,   0x1F, 0x03, 0x00, 0xDF, 0x01, 0x00};
  auto x = imageSize(vp8x);
  ASSERT_TRUE(x.has_value());
  EXPECT_EQ(*x, std::make_pair(800, 480));

  EXPECT_FALSE(imageSize({}).has_value());
  EXPECT_FALSE(
      imageSize({'n', 'o', 't', ' ', 'a', 'n', ' ', 'i', 'm', 'a', 'g', 'e'})
          .has_value());
}

TEST(VideoMediaTest, ReferenceCountsFollowTheH3Limits) {
  using namespace tt::domain::video;
  EXPECT_NO_THROW(checkReferenceCounts(9, 3, 0));  // 12 in total
  EXPECT_NO_THROW(checkReferenceCounts(1, 0, 3));
  auto message = [](size_t i, size_t v, size_t a) {
    try {
      checkReferenceCounts(i, v, a);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  EXPECT_NE(message(0, 0, 0).find("at least one reference"), std::string::npos);
  EXPECT_EQ(message(10, 0, 0), "H3 accepts at most 9 image references, got 10");
  EXPECT_EQ(message(1, 4, 0), "H3 accepts at most 3 video references, got 4");
  EXPECT_EQ(message(1, 0, 4), "H3 accepts at most 3 audio references, got 4");
  EXPECT_EQ(message(9, 3, 1),
            "H3 accepts at most 12 references in total, got 13");
  EXPECT_NE(message(0, 0, 2).find("paired with at least one image or video"),
            std::string::npos);
}

TEST(VideoMediaTest,
     ReferenceClipsMustBeTwoToFifteenSecondsAndFifteenCombined) {
  using namespace tt::domain::video;
  EXPECT_NO_THROW(checkReferenceClipDurations({2.0, 13.0}, {15.0}));
  EXPECT_THROW(checkReferenceClipDurations({1.9}, {}), std::invalid_argument);
  EXPECT_THROW(checkReferenceClipDurations({}, {15.5}), std::invalid_argument);
  // the messages are Python's, character for character
  auto message = [](std::vector<double> v, std::vector<double> a) {
    try {
      checkReferenceClipDurations(v, a);
    } catch (const std::invalid_argument& e) {
      return std::string(e.what());
    }
    return std::string();
  };
  EXPECT_EQ(message({1.9}, {}),
            "videos[0] is 1.9 s; each videos clip must be 2\u201315 s");
  EXPECT_EQ(message({}, {15.5}),
            "audios[0] is 15.5 s; each audios clip must be 2\u201315 s");
  // each clip is fine, together they are 16 s
  EXPECT_EQ(message({8.0, 8.0}, {}),
            "combined videos duration is 16 s; must be \u2264 15 s");
}

TEST(VideoMediaTest, ClipProbeReadsDurationSizeFpsAndChannels) {
  using namespace tt::domain::video;
  Json::Value root;
  std::istringstream in(
      R"({"streams":[{"codec_type":"video","width":640,"height":360,
      "avg_frame_rate":"30000/1001"},{"codec_type":"audio","channels":2}],
      "format":{"duration":"4.250000"}})");
  Json::CharReaderBuilder builder;
  std::string errors;
  ASSERT_TRUE(Json::parseFromStream(builder, in, &root, &errors));
  const ClipProbe probe = clipProbeFromJson(root);
  EXPECT_DOUBLE_EQ(probe.durationSeconds, 4.25);
  ASSERT_TRUE(probe.size.has_value());
  EXPECT_EQ(*probe.size, std::make_pair(640, 360));
  ASSERT_TRUE(probe.fps.has_value());
  EXPECT_NEAR(*probe.fps, 29.97, 0.01);
  EXPECT_EQ(probe.audioChannels, 2);

  Json::Value noDuration;
  noDuration["format"]["format_name"] = "x";
  EXPECT_THROW(clipProbeFromJson(noDuration), std::invalid_argument);
}

TEST(VideoMediaTest, ImagePromptsAreCheckedAtSubmit) {
  using namespace tt::domain::video;
  using media_test::statusOf;
  const std::string good = media_test::toBase64(media_test::pngHeader(64, 64));
  const std::string tiny =
      media_test::toBase64(media_test::pngHeader(100, 100));
  const std::string huge =
      media_test::toBase64(media_test::pngHeader(6000, 300));

  auto parse = [](const Json::Value& json) {
    return VideoGenerateRequest::fromJson(json, 1);
  };
  // Wan: any decodable image is accepted, whatever its size
  EXPECT_EQ(
      statusOf(parse(media_test::requestWithPrompts({{good, 0}, {tiny, 80}})),
               VideoDeployment::ImageOnly),
      0);
  // not an image: 422 and the field named
  std::string message;
  EXPECT_EQ(
      statusOf(parse(media_test::requestWithPrompts({{"bm90IGFuIGltYWdl", 0}})),
               VideoDeployment::ImageOnly, &message),
      422);
  EXPECT_NE(message.find("image_prompts[0] is not a decodable image"),
            std::string::npos);
  EXPECT_EQ(statusOf(parse(media_test::requestWithPrompts({{"!!!", 0}})),
                     VideoDeployment::ImageOnly),
            422);
  // MiniMax-H3: the keyframe sides must be 256..5760
  EXPECT_EQ(statusOf(parse(media_test::requestWithPrompts({{tiny, 0}})),
                     VideoDeployment::Fl2va, &message),
            422);
  EXPECT_NE(message.find("each side must be from 256 to 5760"),
            std::string::npos);
  EXPECT_EQ(statusOf(parse(media_test::requestWithPrompts({{huge, 0}})),
                     VideoDeployment::Fl2va),
            422);
  const std::string ok = media_test::toBase64(media_test::pngHeader(1280, 720));
  EXPECT_EQ(statusOf(parse(media_test::requestWithPrompts({{ok, 0}, {ok, -1}})),
                     VideoDeployment::Fl2va),
            0);
  // FL2VA: two keyframes at the most, frame_pos 0 or -1
  EXPECT_EQ(
      statusOf(
          parse(media_test::requestWithPrompts({{ok, 0}, {ok, -1}, {ok, 5}})),
          VideoDeployment::Fl2va, &message),
      422);
  EXPECT_NE(message.find("at most two image_prompts"), std::string::npos);
  EXPECT_EQ(statusOf(parse(media_test::requestWithPrompts({{ok, 7}})),
                     VideoDeployment::Fl2va, &message),
            422);
  EXPECT_NE(message.find("must be 0 (first) or -1 (last)"), std::string::npos);
}

namespace h3_test {

template <typename Fn>
std::string refusal(Fn&& fn) {
  try {
    fn();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return {};
}

}  // namespace h3_test

TEST(H3AdmissionTest, AspectRatioAndDurationFollowPythonsRulesAndWords) {
  using namespace tt::domain::video::h3;
  EXPECT_EQ(parseAspectRatio("16:9"), std::make_pair(16, 9));
  EXPECT_EQ(parseAspectRatio("16x9"), std::make_pair(16, 9));
  EXPECT_EQ(parseAspectRatio(" 4 / 3 "), std::make_pair(4, 3));
  EXPECT_EQ(parseAspectRatio("016:09"),
            std::make_pair(16, 9));  // Python int("016")
  const std::string served = "supported: 21:9, 16:9, 4:3, 1:1, 3:4, 9:16";
  EXPECT_EQ(h3_test::refusal([] { parseAspectRatio("7:5"); }),
            "aspect_ratio 7:5 is not served; " + served);
  EXPECT_EQ(h3_test::refusal([] { parseAspectRatio("abc"); }),
            "aspect_ratio must look like 'W:H' (got 'abc'); " + served);
  EXPECT_EQ(h3_test::refusal([] { parseAspectRatio("1:2:3"); }),
            "aspect_ratio must look like 'W:H' (got '1:2:3'); " + served);
  // a number too long for an int is "not served", not an overflow
  EXPECT_EQ(
      h3_test::refusal([] { parseAspectRatio("99999999999999999999:1"); }),
      "aspect_ratio 99999999999999999999:1 is not served; " + served);

  for (double ok : {4.0, 5.0, 15.0}) EXPECT_NO_THROW(validateDuration(ok));
  EXPECT_EQ(h3_test::refusal([] { validateDuration(3); }),
            "duration must be a whole number of seconds from 4 to 15; got 3");
  EXPECT_EQ(h3_test::refusal([] { validateDuration(16); }),
            "duration must be a whole number of seconds from 4 to 15; got 16");
  EXPECT_EQ(h3_test::refusal([] { validateDuration(4.5); }),
            "duration must be a whole number of seconds from 4 to 15; got 4.5");
}

TEST(H3AdmissionTest, CanvasKeyframeAndReferenceShapesFollowPython) {
  using namespace tt::domain::video::h3;
  EXPECT_NO_THROW(validateExplicitCanvas(480, 832));
  EXPECT_EQ(h3_test::refusal([] { validateExplicitCanvas(481, 832); }),
            "canvas 481x832 must be a multiple of 32 on both axes");
  EXPECT_EQ(h3_test::refusal([] { validateExplicitCanvas(1088, 1024); }),
            "canvas 1088x1024 exceeds the 1032192-pixel area cap");
  EXPECT_EQ(h3_test::refusal([] { validateExplicitCanvas(128, 1024); }),
            "canvas 128x1024 is outside the 1:4 to 4:1 aspect ratio range");
  EXPECT_NO_THROW(validateKeyframeAspectRatio("image_prompts[0]", 1024, 256));
  EXPECT_EQ(
      h3_test::refusal(
          [] { validateKeyframeAspectRatio("image_prompts[1]", 1600, 300); }),
      "image_prompts[1] is 1600x300; its aspect ratio must be from 1:4 to 4:1");
  EXPECT_NO_THROW(checkReferenceAspectRatio("references.images[0]", 400, 100));
  EXPECT_EQ(h3_test::refusal([] {
              checkReferenceAspectRatio("references.images[0]", 1000, 100);
            }),
            "references.images[0] must be within 1:4 and 4:1, got 1000x100");

  // admit_request: the whole check, in Python's order
  const std::vector<std::pair<std::string, std::pair<int, int>>> none;
  EXPECT_EQ(h3_test::refusal([&] {
              admitRequest(std::nullopt, std::nullopt, 480, std::nullopt, none,
                           std::nullopt);
            }),
            "pass both height and width, or neither");
  EXPECT_EQ(
      h3_test::refusal([&] {
        admitRequest("7:5", 3.0, std::nullopt, std::nullopt, none,
                     std::nullopt);
      }).substr(0, 20),
      "aspect_ratio 7:5 is ");  // the ratio is checked before the duration
  EXPECT_EQ(h3_test::refusal([&] {
              admitRequest(std::nullopt, std::nullopt, std::nullopt,
                           std::nullopt, {{"image_prompts[0]", {1024, 256}}},
                           std::vector<ReferenceInfo>{});
            }),
            "references (ref2va) and keyframes (fl2va) are different tasks");

  auto withReference = [&](ReferenceInfo info) {
    return h3_test::refusal([&] {
      admitRequest(std::nullopt, std::nullopt, std::nullopt, std::nullopt, none,
                   std::vector<ReferenceInfo>{info});
    });
  };
  EXPECT_EQ(withReference({"references.videos[0]", "video",
                           std::make_pair(64, 64), std::nullopt, 2}),
            "references.videos[0] reports no frame rate");
  EXPECT_EQ(withReference({"references.videos[0]", "video",
                           std::make_pair(64, 64), 10.0, std::nullopt}),
            "");  // a silent video is fine
  EXPECT_EQ(withReference({"references.audios[0]", "audio", std::nullopt,
                           std::nullopt, std::nullopt}),
            "references.audios[0] has no audio stream");
  EXPECT_EQ(
      withReference(
          {"references.audios[0]", "audio", std::nullopt, std::nullopt, 3}),
      "references.audios[0] has 3 audio channels; must be mono or stereo");
  EXPECT_EQ(withReference({"references.audios[0]", "audio", std::nullopt,
                           std::nullopt, 1}),
            "");
}

TEST(VideoMediaTest, MiniMaxH3RequestsAreAdmittedAtSubmitLikePython) {
  using namespace tt::domain::video;
  using media_test::statusOf;
  const std::string ok = media_test::toBase64(media_test::pngHeader(1280, 720));
  const std::string wide =
      media_test::toBase64(media_test::pngHeader(1600, 300));
  auto parse = [](const Json::Value& json) {
    return VideoGenerateRequest::fromJson(json, 1);
  };
  std::string message;

  // text only (t2va): the aspect ratio and the duration are checked at submit
  Json::Value text;
  text["prompt"] = "a stream";
  EXPECT_EQ(statusOf(parse(text), VideoDeployment::H3Text), 0);
  text["aspect_ratio"] = "7:5";
  EXPECT_EQ(statusOf(parse(text), VideoDeployment::H3Text, &message), 422);
  EXPECT_NE(message.find("aspect_ratio 7:5 is not served"), std::string::npos);
  // the same request on a model without the envelope is not refused here
  EXPECT_EQ(statusOf(parse(text), VideoDeployment::Text), 0);
  EXPECT_EQ(statusOf(parse(text), VideoDeployment::ImageOnly), 0);

  Json::Value timed;
  timed["prompt"] = "a stream";
  timed["duration"] = 3;
  EXPECT_EQ(statusOf(parse(timed), VideoDeployment::H3Text, &message), 422);
  EXPECT_NE(
      message.find(
          "duration must be a whole number of seconds from 4 to 15; got 3"),
      std::string::npos);
  EXPECT_EQ(statusOf(parse(timed), VideoDeployment::Text), 0);

  // an explicit canvas needs both sides, on the grid, inside the area cap
  Json::Value canvas;
  canvas["prompt"] = "a stream";
  canvas["height"] = 480;
  EXPECT_EQ(statusOf(parse(canvas), VideoDeployment::H3Text, &message), 422);
  EXPECT_EQ(message, "pass both height and width, or neither");
  canvas["width"] = 833;
  EXPECT_EQ(statusOf(parse(canvas), VideoDeployment::H3Text, &message), 422);
  EXPECT_EQ(message, "canvas 480x833 must be a multiple of 32 on both axes");
  canvas["width"] = 832;
  EXPECT_EQ(statusOf(parse(canvas), VideoDeployment::H3Text), 0);

  // FL2VA: a keyframe more than 4:1 wide passes the side rule but not the
  // envelope
  EXPECT_EQ(statusOf(parse(media_test::requestWithPrompts({{ok, 0}, {ok, -1}})),
                     VideoDeployment::Fl2va),
            0);
  EXPECT_EQ(statusOf(parse(media_test::requestWithPrompts({{wide, 0}})),
                     VideoDeployment::Fl2va, &message),
            422);
  EXPECT_EQ(
      message,
      "image_prompts[0] is 1600x300; its aspect ratio must be from 1:4 to 4:1");

  // Ref2VA: a reference image must be within 1:4 and 4:1
  Json::Value refs;
  refs["prompt"] = "a stream";
  refs["references"]["images"].append(Json::Value(Json::objectValue));
  refs["references"]["images"][0]["b64"] =
      media_test::toBase64(media_test::pngHeader(1000, 100));
  EXPECT_EQ(statusOf(parse(refs), VideoDeployment::Ref2va, &message), 422);
  EXPECT_EQ(message,
            "references.images[0] must be within 1:4 and 4:1, got 1000x100");
  refs["references"]["images"][0]["b64"] = ok;
  refs["aspect_ratio"] = "16:9";
  EXPECT_EQ(statusOf(parse(refs), VideoDeployment::Ref2va), 0);
  refs["aspect_ratio"] = "7:5";
  EXPECT_EQ(statusOf(parse(refs), VideoDeployment::Ref2va, &message), 422);
  EXPECT_NE(message.find("not served"), std::string::npos);
}

TEST(VideoMediaTest, InlineMediaOverTheCapIs413AndOneImageOverItsCapIs422) {
  using namespace tt::domain::video;
  using media_test::statusOf;
  // Over the per-image cap (40,000,000 base64 chars): 422, named
  Json::Value one = media_test::requestWithPrompts(
      {{std::string(kMaxBase64ImageLen + 4, 'A'), 0}});
  std::string message;
  EXPECT_EQ(statusOf(VideoGenerateRequest::fromJson(one, 1),
                     VideoDeployment::ImageOnly, &message),
            422);
  EXPECT_NE(message.find("exceeds the 40000000-char cap"), std::string::npos);
  // Two images that each fit but together pass 64,000,000 chars: 413
  const std::string big(kMaxBase64ImageLen - 8, 'A');
  Json::Value two = media_test::requestWithPrompts({{big, 0}, {big, 1}});
  EXPECT_EQ(statusOf(VideoGenerateRequest::fromJson(two, 1),
                     VideoDeployment::ImageOnly, &message),
            413);
  EXPECT_NE(message.find("Inline media totals"), std::string::npos);
}

TEST(VideoMediaTest, ReferencesAreCountedAndProbedAtSubmit) {
  using namespace tt::domain::video;
  using media_test::statusOf;
  const std::string png = media_test::toBase64(media_test::pngHeader(64, 64));
  Json::Value json;
  json["prompt"] = "a stream";
  json["references"]["images"].append(Json::Value(Json::objectValue));
  json["references"]["images"][0]["b64"] = png;
  EXPECT_EQ(statusOf(VideoGenerateRequest::fromJson(json, 1),
                     VideoDeployment::Ref2va),
            0);

  // audio alone: 422 (nothing to condition the picture on)
  Json::Value audio;
  audio["prompt"] = "a stream";
  audio["references"]["audios"].append(Json::Value(Json::objectValue));
  audio["references"]["audios"][0]["b64"] = "aGVsbG8=";
  std::string message;
  EXPECT_EQ(statusOf(VideoGenerateRequest::fromJson(audio, 1),
                     VideoDeployment::Ref2va, &message),
            422);
  EXPECT_NE(message.find("paired with at least one image or video"),
            std::string::npos);

  // a video that is not a container: ffprobe cannot read it, 422 and named
  Json::Value video = json;
  video["references"]["videos"].append(Json::Value(Json::objectValue));
  video["references"]["videos"][0]["b64"] = "aGVsbG8gd29ybGQ=";
  EXPECT_EQ(statusOf(VideoGenerateRequest::fromJson(video, 1),
                     VideoDeployment::Ref2va, &message),
            422);
  EXPECT_NE(message.find("references.videos[0] could not be read"),
            std::string::npos);

  // ten images: over the limit of nine
  Json::Value many = json;
  for (int i = 0; i < 9; ++i)
    many["references"]["images"].append(many["references"]["images"][0]);
  EXPECT_EQ(statusOf(VideoGenerateRequest::fromJson(many, 1),
                     VideoDeployment::Ref2va, &message),
            422);
  EXPECT_NE(message.find("at most 9 image references"), std::string::npos);
}

TEST(VideoMediaTest, MediaUrlsAreRecognised) {
  using namespace tt::domain::video;
  EXPECT_TRUE(
      isMediaUrl("https://bucket.s3.amazonaws.com/a.png?X-Amz-Signature=1"));
  EXPECT_TRUE(isMediaUrl("HTTP://example.com/a.png"));
  EXPECT_FALSE(isMediaUrl("iVBORw0KGgo="));
  EXPECT_FALSE(isMediaUrl("ftp://example.com/a.png"));
}
