// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "domain/video/generations_request.hpp"

#include <gtest/gtest.h>
#include <json/json.h>

#include <string>

using tt::domain::video::kGenerationsSeedMax;
using tt::domain::video::mediaErrorDetail;
using tt::domain::video::MediaRequestError;
namespace detail = tt::domain::video::detail;

namespace {

/** "field:type" of the only error in `errors`. */
std::string only(const Json::Value& errors) {
  EXPECT_EQ(errors.size(), 1u);
  if (errors.size() != 1) return "";
  const Json::Value& loc = errors[0]["loc"];
  EXPECT_EQ(loc[0].asString(), "body");
  return (loc.size() > 1 ? loc[1].asString() : "") + ":" +
         errors[0]["type"].asString();
}

}  // namespace

TEST(GenerationsRequest, UnknownFieldsAndANonObjectAreRefused) {
  Json::Value errors(Json::arrayValue);
  Json::Value body;
  body["prompt"] = "p";
  body["steps"] = 4;
  EXPECT_TRUE(detail::checkFields(body, {"prompt"}, errors));
  EXPECT_EQ(only(errors), "steps:extra_forbidden");

  Json::Value list(Json::arrayValue);
  errors = Json::Value(Json::arrayValue);
  EXPECT_FALSE(detail::checkFields(list, {"prompt"}, errors));
  EXPECT_EQ(only(errors), ":dict_type");
}

TEST(GenerationsRequest, Prompt) {
  auto check = [](const Json::Value& prompt, bool notBlank) {
    Json::Value body(Json::objectValue), errors(Json::arrayValue);
    if (!prompt.isNull()) body["prompt"] = prompt;
    detail::checkPrompt(body, errors, notBlank);
    return errors.empty() ? std::string() : only(errors);
  };
  EXPECT_EQ(check(Json::Value(), false), "prompt:missing");
  EXPECT_EQ(check(3, false), "prompt:string_type");
  EXPECT_EQ(check("", false), "prompt:string_too_short");
  EXPECT_EQ(check("   ", false), "");
  EXPECT_EQ(check("   ", true), "prompt:value_error");
  EXPECT_EQ(check("a stream", true), "");
}

TEST(GenerationsRequest, Seed) {
  auto check = [](const Json::Value& seed, std::string* error) {
    Json::Value body(Json::objectValue), errors(Json::arrayValue);
    body["seed"] = seed;
    const auto got = detail::checkSeed(body, errors);
    *error = errors.empty() ? "" : only(errors);
    return got;
  };
  std::string error;
  EXPECT_EQ(check(7, &error), 7);
  EXPECT_EQ(check(Json::Int64(kGenerationsSeedMax), &error),
            kGenerationsSeedMax);
  EXPECT_FALSE(check(Json::Value(), &error).has_value());
  EXPECT_EQ(error, "");
  EXPECT_FALSE(check(-1, &error).has_value());
  EXPECT_EQ(error, "seed:greater_than_equal");
  EXPECT_FALSE(check(Json::Int64(kGenerationsSeedMax) + 1, &error).has_value());
  EXPECT_EQ(error, "seed:less_than_equal");
  EXPECT_FALSE(check(Json::Value::maxUInt64, &error).has_value());
  EXPECT_EQ(error, "seed:less_than_equal");
  EXPECT_FALSE(check("7", &error).has_value());
  EXPECT_EQ(error, "seed:int_type");
  EXPECT_FALSE(check(true, &error).has_value());
  EXPECT_EQ(error, "seed:int_type");

  for (int i = 0; i < 100; ++i) {
    const int64_t seed = detail::randomSeed();
    EXPECT_GE(seed, 0);
    EXPECT_LE(seed, kGenerationsSeedMax);
  }
}

TEST(GenerationsRequest, OneOf) {
  Json::Value body(Json::objectValue), errors(Json::arrayValue);
  EXPECT_FALSE(detail::checkOneOf(body, "size", {"480p"}, false, errors));
  EXPECT_TRUE(errors.empty());
  EXPECT_FALSE(detail::checkOneOf(body, "size", {"480p"}, true, errors));
  EXPECT_EQ(only(errors), "size:missing");

  body["size"] = "1080p";
  errors = Json::Value(Json::arrayValue);
  EXPECT_FALSE(
      detail::checkOneOf(body, "size", {"480p", "720p"}, true, errors));
  EXPECT_EQ(only(errors), "size:literal_error");
  EXPECT_EQ(errors[0]["msg"].asString(), "Input should be '480p' or '720p'");

  body["size"] = "720p";
  errors = Json::Value(Json::arrayValue);
  EXPECT_EQ(*detail::checkOneOf(body, "size", {"480p", "720p"}, true, errors),
            "720p");
  EXPECT_TRUE(errors.empty());
}

TEST(GenerationsRequest, MediaIsAUrlOrADataUriOfItsKind) {
  Json::Value errors(Json::arrayValue);
  EXPECT_EQ(*detail::mediaValue("data:image/png;base64,QUJD", "image",
                                "first_frame", std::nullopt, errors),
            "QUJD");
  EXPECT_EQ(*detail::mediaValue("DATA:Image/x-icon;base64,QUJD", "image",
                                "first_frame", std::nullopt, errors),
            "QUJD");
  EXPECT_EQ(*detail::mediaValue("https://example.com/a.png", "image",
                                "first_frame", std::nullopt, errors),
            "https://example.com/a.png");
  EXPECT_EQ(*detail::mediaValue("data:audio/wav;base64,QUJD", "audio", "audios",
                                0, errors),
            "QUJD");
  EXPECT_TRUE(errors.empty());

  // Bare base64, another kind, no subtype: each an error at its loc.
  for (const char* value : {"QUJD", "data:video/mp4;base64,QUJD",
                            "data:image/;base64,QUJD", "data:image/png,QUJD"}) {
    errors = Json::Value(Json::arrayValue);
    EXPECT_FALSE(detail::mediaValue(value, "image", "images", 2, errors))
        << value;
    ASSERT_EQ(errors.size(), 1u) << value;
    EXPECT_EQ(errors[0]["loc"][1].asString(), "images");
    EXPECT_EQ(errors[0]["loc"][2].asInt(), 2);
    EXPECT_EQ(errors[0]["type"].asString(), "value_error");
  }
  errors = Json::Value(Json::arrayValue);
  EXPECT_FALSE(
      detail::mediaValue(5, "image", "first_frame", std::nullopt, errors));
  EXPECT_EQ(only(errors), "first_frame:string_type");
}

TEST(GenerationsRequest, AnInlineFileOverItsCapIs413) {
  EXPECT_NO_THROW(
      detail::checkMediaSize(std::string(40'000'000, 'A'), "image"));
  try {
    detail::checkMediaSize(std::string(40'000'004, 'A'), "image");
    FAIL() << "expected a 413";
  } catch (const MediaRequestError& e) {
    EXPECT_EQ(e.status(), 413);
    EXPECT_STREQ(e.what(), "An image input is over 30000000 bytes");
  }
  EXPECT_THROW(detail::checkMediaSize(std::string(20'000'004, 'A'), "audio"),
               MediaRequestError);
  EXPECT_NO_THROW(
      detail::checkMediaSize(std::string(20'000'004, 'A'), "video"));
}

TEST(GenerationsRequest, AMediaErrorNamesTheClientsField) {
  Json::Value translated;
  Json::Value first, last;
  first["frame_pos"] = 0;
  last["frame_pos"] = -1;
  translated["image_prompts"].append(last);
  translated["image_prompts"].append(first);

  auto loc = [&](const std::string& message) {
    const Json::Value errors = mediaErrorDetail(message, translated);
    EXPECT_EQ(errors.size(), 1u);
    EXPECT_EQ(errors[0]["msg"].asString(), message);
    EXPECT_EQ(errors[0]["type"].asString(), "value_error");
    Json::StreamWriterBuilder writer;
    writer["indentation"] = "";
    return Json::writeString(writer, errors[0]["loc"]);
  };
  EXPECT_EQ(loc("image_prompts[0] is 1x1; each side must be from 256"),
            R"(["body","last_frame"])");
  EXPECT_EQ(loc("image_prompts[1] is not a decodable image"),
            R"(["body","first_frame"])");
  EXPECT_EQ(loc("references.images[3] must be within 1:4 and 4:1"),
            R"(["body","images",3])");
  EXPECT_EQ(loc("references.videos[0] could not be read (no duration)"),
            R"(["body","videos",0])");
  EXPECT_EQ(loc("audios[1] is 1 s; each audios clip must be 2-15 s"),
            R"(["body","audios",1])");
  EXPECT_EQ(loc("Media URL fetch failed: timeout"), R"(["body"])");
  EXPECT_EQ(loc("combined videos duration is 20 s"), R"(["body"])");
}
