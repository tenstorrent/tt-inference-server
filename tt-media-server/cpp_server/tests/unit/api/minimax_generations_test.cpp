// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "domain/video/minimax_generations.hpp"

#include <gtest/gtest.h>
#include <json/json.h>

#include <cstdlib>
#include <functional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "domain/video/video_deployment.hpp"
#include "domain/video/video_job.hpp"
#include "domain/video_generate_request.hpp"

using tt::domain::VideoGenerateRequest;
using tt::domain::video::h3Canvas;
using tt::domain::video::h3NumFrames;
using tt::domain::video::kGenerationsSeedMax;
using tt::domain::video::MediaRequestError;
using tt::domain::video::miniMaxFl2vaBody;
using tt::domain::video::miniMaxGenerationsJob;
using tt::domain::video::miniMaxModelId;
using tt::domain::video::miniMaxRef2vaBody;
using tt::domain::video::miniMaxT2vaBody;
using tt::domain::video::ValidationErrors;

using Errors = std::set<std::pair<std::string, std::string>>;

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

/** The (field, type) of each error `translate` reports for `body`. */
Errors errorsOf(const std::function<Json::Value(const Json::Value&)>& translate,
                const Json::Value& body) {
  try {
    translate(body);
  } catch (const ValidationErrors& e) {
    Errors found;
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

Errors ref2vaErrors(const Json::Value& body) {
  return errorsOf(miniMaxRef2vaBody, body);
}

Errors fl2vaErrors(const Json::Value& body) {
  return errorsOf(miniMaxFl2vaBody, body);
}

const char* const IMAGE = "data:image/png;base64,QUJD";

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

TEST(MiniMaxGenerations, SoundtrackFlagsFollowTheVideos) {
  Json::Value b = clientBody();
  b["use_audio"] = Json::Value(Json::arrayValue);
  EXPECT_NO_THROW(miniMaxRef2vaBody(b));
  b["videos"].append("data:video/mp4;base64,VklE");
  b["videos"].append("https://example.com/b.mp4");
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"", "value_error"}}));
  b["use_audio"].append(false);
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"", "value_error"}}));
  b["use_audio"].append("bad");
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"use_audio", "bool_type"}}));
  b["use_audio"][1] = true;
  const auto req = VideoGenerateRequest::fromJson(miniMaxRef2vaBody(b), 1);
  const auto json = req.toJson();
  const auto& videos = json["references"]["videos"];
  ASSERT_TRUE(videos[0]["use_audio"].isBool());
  EXPECT_FALSE(videos[0]["use_audio"].asBool());
  EXPECT_TRUE(videos[1]["use_audio"].asBool());
  b["use_audio"].append(true);
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"", "value_error"}}));
}

TEST(MiniMaxGenerations, OnlyEnabledSoundtracksCountAgainstAudioLimits) {
  using tt::domain::video::checkReferenceClipDurations;
  using tt::domain::video::ClipProbe;
  using tt::domain::video::detail::ReferenceDurations;
  ReferenceDurations clips;
  ClipProbe video;
  video.durationSeconds = 5;
  video.audioChannels = 2;
  clips.add(video, true, true);
  ClipProbe audio;
  audio.durationSeconds = 10;
  audio.audioChannels = 1;
  clips.add(audio, false, true);
  ASSERT_EQ(clips.audios.size(), 2u);
  EXPECT_NO_THROW(checkReferenceClipDurations(clips.videos, clips.audios));
  clips.audios.back() = 11;
  EXPECT_THROW(checkReferenceClipDurations(clips.videos, clips.audios),
               std::invalid_argument);

  ReferenceDurations mixed;
  video.durationSeconds = 3;
  for (int i = 0; i < 3; ++i) mixed.add(video, true, true);
  EXPECT_NO_THROW(checkReferenceClipDurations(mixed.videos, mixed.audios));
  audio.durationSeconds = 3;
  mixed.add(audio, false, true);
  EXPECT_THROW(checkReferenceClipDurations(mixed.videos, mixed.audios),
               std::invalid_argument);

  ReferenceDurations muted;
  video.audioChannels = 6;
  muted.add(video, true, false);
  EXPECT_FALSE(video.audioChannels.has_value());
  ClipProbe silent;
  silent.durationSeconds = 3;
  muted.add(silent, true, true);
  muted.add(audio, false, true);
  EXPECT_EQ(muted.videos.size(), 2u);
  EXPECT_EQ(muted.audios.size(), 1u);
  EXPECT_NO_THROW(checkReferenceClipDurations(muted.videos, muted.audios));
}

TEST(MiniMaxGenerations, RefusesWhatPythonRefuses) {
  // The create-contract cases of a references model (test_module/
  // load_param_tests/video_generation_api_contract_test.py).
  struct Case {
    const char* field;
    Json::Value value;  // null: the field is left out
    const char* type;
  };
  Json::Value tooMany(Json::arrayValue);
  for (int i = 0; i < 10; ++i) tooMany.append(IMAGE);
  Json::Value fourVideos(Json::arrayValue), fourAudios(Json::arrayValue);
  for (int i = 0; i < 4; ++i) {
    fourVideos.append("data:video/mp4;base64,AAAA");
    fourAudios.append("data:audio/wav;base64,AAAA");
  }
  Json::Value bare(Json::arrayValue);
  bare.append("QUJD");
  const Case cases[] = {
      {"prompt", Json::Value(), "missing"},
      {"prompt", "", "string_too_short"},
      {"prompt", "   ", "value_error"},
      {"aspect_ratio", "2:1", "value_error"},
      {"aspect_ratio", "adaptive", "literal_error"},
      {"size", "4K", "literal_error"},
      {"duration", 3, "greater_than_equal"},
      {"duration", 16, "less_than_equal"},
      {"seed", -1, "greater_than_equal"},
      {"seed", Json::Int64(kGenerationsSeedMax) + 1, "less_than_equal"},
      {"num_inference_steps", 8, "extra_forbidden"},
      {"negative_prompt", "blurry", "extra_forbidden"},
      {"fps", 24, "extra_forbidden"},
      {"first_frame", IMAGE, "extra_forbidden"},
      {"use_audio", true, "list_type"},
      {"images", tooMany, "too_long"},
      {"videos", fourVideos, "too_long"},
      {"audios", fourAudios, "too_long"},
      {"images", bare, "value_error"},
      {"images", IMAGE, "list_type"},
  };
  for (const Case& c : cases) {
    Json::Value b = clientBody();
    if (c.value.isNull()) {
      b.removeMember(c.field);
    } else {
      b[c.field] = c.value;
    }
    EXPECT_EQ(ref2vaErrors(b), (Errors{{c.field, c.type}})) << c.field;
  }

  // Every problem is reported, not just the first.
  Json::Value b = clientBody();
  b["aspect_ratio"] = "2:1";
  b["size"] = "4K";
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"aspect_ratio", "value_error"},
                                     {"size", "literal_error"}}));

  // The reference rules are about the body: at least one image or video, at
  // most 12 references.
  b = clientBody();
  b.removeMember("images");
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"", "value_error"}}));
  b["audios"].append("data:audio/wav;base64,AAAA");
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"", "value_error"}}));
  b = clientBody();
  for (int i = 0; i < 8; ++i) b["images"].append(IMAGE);
  for (int i = 0; i < 3; ++i) b["videos"].append("data:video/mp4;base64,AAAA");
  b["audios"].append("data:audio/wav;base64,AAAA");
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"", "value_error"}}));

  EXPECT_EQ(ref2vaErrors(Json::Value("x")), (Errors{{"", "dict_type"}}));
}

TEST(MiniMaxGenerations, DefaultsAreRecordedAndTheRatioNormalized) {
  Json::Value b;
  b["prompt"] = "a stream";
  b["aspect_ratio"] = " 9 x 16 ";
  b["images"].append(IMAGE);
  const Json::Value out = miniMaxRef2vaBody(b);
  EXPECT_EQ(out["aspect_ratio"].asString(), "9:16");
  EXPECT_EQ(out["duration"].asInt(), 5);
  ASSERT_TRUE(out["seed"].isIntegral());
  EXPECT_GE(out["seed"].asInt64(), 0);
  EXPECT_LE(out["seed"].asInt64(), kGenerationsSeedMax);
  // Only the groups sent: the Ref2VA route refuses a null group.
  EXPECT_EQ(out["references"].getMemberNames(),
            std::vector<std::string>{"images"});
  EXPECT_NO_THROW(VideoGenerateRequest::fromJson(out, 1));

  b.removeMember("aspect_ratio");
  EXPECT_EQ(miniMaxRef2vaBody(b)["aspect_ratio"].asString(), "16:9");
}

TEST(MiniMaxGenerations, AnInlineFileOverItsCapIs413) {
  Json::Value b = clientBody();
  b["audios"].append("data:audio/wav;base64," + std::string(20'000'004, 'A'));
  try {
    miniMaxRef2vaBody(b);
    FAIL() << "expected a 413";
  } catch (const MediaRequestError& e) {
    EXPECT_EQ(e.status(), 413);
    EXPECT_STREQ(e.what(), "An audio input is over 15000000 bytes");
  }
}

TEST(MiniMaxGenerations, ModelIdFollowsTheServedRunner) {
  setenv("MODEL_RUNNER", "tt-minimax-h3-ref2va-lightx2v", 1);
  EXPECT_EQ(miniMaxModelId(), "lightx2v/minimax-h3-ref2va-lightx2v");
  setenv("MODEL_RUNNER", "tt-minimax-h3-ref2va", 1);
  EXPECT_EQ(miniMaxModelId(), "minimaxai/minimax-h3-ref2va");
  setenv("MODEL_RUNNER", "tt-minimax-h3-ref2va-hyperflow", 1);
  EXPECT_EQ(miniMaxModelId(), "videorebirthai/minimax-h3-ref2va-hyperflow");
  setenv("MODEL_RUNNER", "tt-minimax-h3-ref2va-fasth3-omni", 1);
  EXPECT_EQ(miniMaxModelId(), "fastvideo/minimax-h3-ref2va-fasth3-omni");
  setenv("MODEL_RUNNER", "tt-minimax-h3-t2va-fasth3", 1);
  EXPECT_EQ(miniMaxModelId(), "fastvideo/minimax-h3-t2va-fasth3");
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

  Json::Value out = miniMaxGenerationsJob(job.toPublicJson(), 86400);
  EXPECT_EQ(out["id"].asString(), "abc");
  EXPECT_EQ(out["model"].asString(), "lightx2v/minimax-h3-ref2va-lightx2v");
  EXPECT_EQ(out["status"].asString(), "queued");
  EXPECT_FALSE(out.isMember("outputs"));
  EXPECT_FALSE(out.isMember("expires_at"));

  job.status = tt::domain::video::JobStatus::COMPLETED;
  job.completedAt = 160;
  out = miniMaxGenerationsJob(job.toPublicJson(), 86400);
  EXPECT_EQ(out["expires_at"].asInt64(), 160 + 86400);
  ASSERT_EQ(out["outputs"].size(), 1u);
  Json::Value o = out["outputs"][0];
  EXPECT_EQ(o["url"].asString(), "v1/jobs/abc/content/0");
  EXPECT_EQ(o["content_type"].asString(), "video/mp4");
  EXPECT_EQ(o["type"].asString(), "video");
  EXPECT_EQ(o["seed"].asInt(), 0);
  // 5 s at 24 fps, up to the next 17n + 5 frames; the 16:9 canvas.
  EXPECT_EQ(o["fps"].asInt(), 24);
  EXPECT_EQ(o["num_frames"].asInt(), 124);
  EXPECT_NEAR(o["duration"].asDouble(), 124.0 / 24, 1e-9);
  EXPECT_EQ(o["width"].asInt(), 1344);
  EXPECT_EQ(o["height"].asInt(), 768);
  EXPECT_EQ(o["audio"]["codec"].asString(), "aac");
  EXPECT_EQ(o["audio"]["sample_rate"].asInt(), 32000);
  EXPECT_EQ(o["audio"]["channels"].asInt(), 2);

  const auto published =
      miniMaxGenerationsJob(job.toPublicJson(), 86400, "https://s/o");
  EXPECT_EQ(published["outputs"][0]["url"].asString(), "https://s/o");
  EXPECT_EQ(published["expires_at"].asInt64(), 160 + 86400);

  // A ratio, a duration; then an adaptive request, sized by its keyframe.
  job.requestParameters["aspect_ratio"] = "3:4";
  job.requestParameters["duration"] = 15;
  o = miniMaxGenerationsJob(job.toPublicJson(), 86400)["outputs"][0];
  EXPECT_EQ(o["width"].asInt(), 768);
  EXPECT_EQ(o["height"].asInt(), 1024);
  EXPECT_EQ(o["num_frames"].asInt(), 362);
  job.requestParameters.removeMember("aspect_ratio");
  job.requestParameters["keyframe_width"] = 320;
  job.requestParameters["keyframe_height"] = 256;
  o = miniMaxGenerationsJob(job.toPublicJson(), 86400)["outputs"][0];
  EXPECT_EQ(o["width"].asInt(), 960);
  EXPECT_EQ(o["height"].asInt(), 768);
  unsetenv("MODEL_RUNNER");
}

TEST(MiniMaxGenerations, CanvasAndFramesMatchPython) {
  // Values of test_module/_test_common/video_generation_api.py's h3_canvas
  // and h3_num_frames.
  EXPECT_EQ(h3Canvas(21, 9), std::make_pair(1536, 672));
  EXPECT_EQ(h3Canvas(16, 9), std::make_pair(1344, 768));
  EXPECT_EQ(h3Canvas(4, 3), std::make_pair(1024, 768));
  EXPECT_EQ(h3Canvas(1, 1), std::make_pair(768, 768));
  EXPECT_EQ(h3Canvas(3, 4), std::make_pair(768, 1024));
  EXPECT_EQ(h3Canvas(9, 16), std::make_pair(768, 1344));
  EXPECT_EQ(h3Canvas(1280, 256), std::make_pair(2272, 448));
  EXPECT_EQ(h3Canvas(256, 1024), std::make_pair(512, 2016));
  EXPECT_EQ(h3Canvas(500, 375), std::make_pair(1024, 768));
  const int frames[] = {107, 124, 158, 175, 192, 226,
                        243, 277, 294, 328, 345, 362};
  for (int seconds = 4; seconds <= 15; ++seconds) {
    EXPECT_EQ(h3NumFrames(seconds), frames[seconds - 4]) << seconds;
  }
}

TEST(MiniMaxGenerations, TheRecordKeepsTheKeyframeSizeOnly) {
  VideoGenerateRequest request(1);
  request.prompt = "p";
  request.keyframeSize = std::make_pair(320, 256);
  const Json::Value record = request.toJson(/*withMedia=*/false);
  EXPECT_EQ(record["keyframe_width"].asInt(), 320);
  EXPECT_EQ(record["keyframe_height"].asInt(), 256);
  // Not for the runner.
  EXPECT_FALSE(request.toJson().isMember("keyframe_width"));
}

TEST(MiniMaxGenerations, OnlyTheServedSizeTierIsAccepted) {
  Json::Value b = clientBody();
  b["size"] = "768p";
  EXPECT_NO_THROW(miniMaxRef2vaBody(b));
  b["size"] = "480p";
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"size", "literal_error"}}));
  b["size"] = 768;
  EXPECT_EQ(ref2vaErrors(b), (Errors{{"size", "literal_error"}}));
}

// -- FL2VA -----------------------------------------------------------------

namespace {

Json::Value fl2vaBody() {
  Json::Value b;
  b["prompt"] = "a flower opening";
  b["duration"] = 5;
  return b;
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
  EXPECT_EQ(out["duration"].asInt(), 5);
  EXPECT_TRUE(out["seed"].isIntegral());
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
  // A rule about the body: a frame takes only `adaptive`, and `adaptive`
  // needs a frame.
  Json::Value withFrame = fl2vaBody();
  withFrame["first_frame"] = IMAGE;
  withFrame["aspect_ratio"] = "16:9";
  EXPECT_EQ(fl2vaErrors(withFrame), (Errors{{"", "value_error"}}));
  withFrame.removeMember("first_frame");
  withFrame["last_frame"] = IMAGE;
  EXPECT_EQ(fl2vaErrors(withFrame), (Errors{{"", "value_error"}}));
  withFrame["aspect_ratio"] = "adaptive";
  EXPECT_NO_THROW(miniMaxFl2vaBody(withFrame));

  Json::Value textOnly = fl2vaBody();
  textOnly["aspect_ratio"] = "adaptive";
  EXPECT_EQ(fl2vaErrors(textOnly), (Errors{{"", "value_error"}}));
  textOnly.removeMember("aspect_ratio");
  EXPECT_EQ(miniMaxFl2vaBody(textOnly)["aspect_ratio"].asString(), "16:9");
}

TEST(MiniMaxFl2va, BadFieldsAreRefusedLikeInPython) {
  struct Case {
    const char* field;
    Json::Value value;  // null: the field is left out
    const char* type;
  };
  Json::Value images(Json::arrayValue);
  images.append(IMAGE);
  const Case cases[] = {
      {"prompt", Json::Value(), "missing"},
      {"prompt", "   ", "value_error"},
      {"aspect_ratio", "2:1", "value_error"},
      {"size", "4K", "literal_error"},
      {"duration", 3, "greater_than_equal"},
      {"duration", "five", "int_type"},
      {"seed", -1, "greater_than_equal"},
      {"first_frame", "QUJD", "value_error"},
      {"last_frame", "QUJD", "value_error"},
      {"images", images, "extra_forbidden"},
      {"use_audio", Json::Value(Json::arrayValue), "extra_forbidden"},
      {"fps", 24, "extra_forbidden"},
  };
  for (const Case& c : cases) {
    Json::Value b = fl2vaBody();
    if (c.value.isNull()) {
      b.removeMember(c.field);
    } else {
      b[c.field] = c.value;
    }
    EXPECT_EQ(fl2vaErrors(b), (Errors{{c.field, c.type}})) << c.field;
  }
  Json::Value b = fl2vaBody();
  b["aspect_ratio"] = "2:1";
  b["size"] = "4K";
  EXPECT_EQ(fl2vaErrors(b), (Errors{{"aspect_ratio", "value_error"},
                                    {"size", "literal_error"}}));
}

TEST(MiniMaxT2va, FastH3EnablesGenerationsOutputStore) {
  using tt::domain::video::classifyVideoRunner;
  using tt::domain::video::servesGenerationsApi;
  const auto deployment = classifyVideoRunner("tt-minimax-h3-t2va-fasth3");
  ASSERT_EQ(deployment, tt::domain::video::VideoDeployment::H3Text);
  EXPECT_TRUE(servesGenerationsApi(deployment));
  EXPECT_FALSE(servesGenerationsApi(tt::domain::video::VideoDeployment::Text));
}

TEST(MiniMaxT2va, TakesTheSharedFieldsAndNoKeyframes) {
  Json::Value b;
  b["prompt"] = "a wren sings";
  b["aspect_ratio"] = "9x16";
  b["seed"] = 3;
  const Json::Value out = miniMaxT2vaBody(b);
  EXPECT_EQ(out["aspect_ratio"].asString(), "9:16");
  EXPECT_EQ(out["seed"].asInt(), 3);
  EXPECT_EQ(out["duration"].asInt(), 5);
  EXPECT_TRUE(out["async"].asBool());
  EXPECT_FALSE(out.isMember("image_prompts"));

  b["aspect_ratio"] = "adaptive";
  EXPECT_EQ(errorsOf(miniMaxT2vaBody, b),
            (Errors{{"aspect_ratio", "literal_error"}}));
  b.removeMember("aspect_ratio");
  b["first_frame"] = "https://example.com/a.png";
  EXPECT_EQ(errorsOf(miniMaxT2vaBody, b),
            (Errors{{"first_frame", "extra_forbidden"}}));
}

TEST(MiniMaxFl2va, JobModelIdFollowsTheRunner) {
  setenv("MODEL_RUNNER", "tt-minimax-h3-fl2va", 1);
  EXPECT_EQ(miniMaxModelId(), "minimaxai/minimax-h3-fl2va");
  setenv("MODEL_RUNNER", "tt-minimax-h3-fl2va-lightx2v", 1);
  EXPECT_EQ(miniMaxModelId(), "lightx2v/minimax-h3-fl2va-lightx2v");
  setenv("MODEL_RUNNER", "tt-minimax-h3-fl2va-hyperflow", 1);
  EXPECT_EQ(miniMaxModelId(), "videorebirthai/minimax-h3-fl2va-hyperflow");
  unsetenv("MODEL_RUNNER");
}

TEST(MiniMaxFl2va, OnlyTheServedSizeTierIsAccepted) {
  Json::Value b = fl2vaBody();
  b["size"] = "768p";
  EXPECT_NO_THROW(miniMaxFl2vaBody(b));
  b["size"] = "1080p";
  EXPECT_EQ(fl2vaErrors(b), (Errors{{"size", "literal_error"}}));
}
