// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

// Tests of the C++ runner layer (runtime/dit) that need neither a device nor
// Python: the models (mesh, device parameters, validation, pipeline calls),
// the mp4 export (needs ffmpeg on PATH) and the multihost lockstep.

#include <fcntl.h>
#include <gtest/gtest.h>
#include <json/json.h>
#include <stdlib.h>
#include <unistd.h>

#include <algorithm>
#include <csignal>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>

#include "runtime/dit/device_params.hpp"
#include "runtime/dit/dit_model.hpp"
#include "runtime/dit/dit_models.hpp"
#include "runtime/dit/dit_multihost.hpp"
#include "runtime/dit/media_export.hpp"
#include "runtime/runners/video_request_convert.hpp"

using namespace tt::dit;
namespace fs = std::filesystem;

namespace {

std::unique_ptr<DiTModel> make(const std::string& runner,
                               const std::string& device = "t3k") {
  RunnerConfig c;
  c.modelRunner = runner;
  c.device = device;
  c.outputDir = "/tmp/dit-test-unused";
  return createModel(c);
}

DiTRequest request(const std::string& json) {
  Json::Value v;
  Json::CharReaderBuilder b;
  std::string err;
  std::istringstream in(json);
  EXPECT_TRUE(Json::parseFromStream(b, in, &v, &err)) << err;
  return DiTRequest::fromJson(v);
}

const char* testImg = "aGVsbG8=";  // base64 content is not decoded in C++

struct EnvGuard {
  std::string name;
  explicit EnvGuard(const char* n, const char* value = nullptr) : name(n) {
    if (value)
      ::setenv(n, value, 1);
    else
      ::unsetenv(n);
  }
  ~EnvGuard() { ::unsetenv(name.c_str()); }
};

template <class E>
void expectRefused(const std::function<void()>& fn, const std::string& part) {
  try {
    fn();
    FAIL() << "expected a refusal containing: " << part;
  } catch (const E& e) {
    EXPECT_NE(std::string(e.what()).find(part), std::string::npos) << e.what();
  }
}

}  // namespace

// -- registry and tables ----------------------------------------------------

TEST(DiTRegistry, ServesTheRunnersOfThisServer) {
  const std::vector<std::string> expected = {"tt-ltx-2.3-distilled",
                                             "tt-minimax-h3-fl2va",
                                             "tt-minimax-h3-fl2va-hyperflow",
                                             "tt-minimax-h3-fl2va-lightx2v",
                                             "tt-minimax-h3-ref2va",
                                             "tt-minimax-h3-ref2va-fasth3-omni",
                                             "tt-minimax-h3-ref2va-hyperflow",
                                             "tt-minimax-h3-ref2va-lightx2v",
                                             "tt-minimax-h3-t2va-fasth3",
                                             "tt-mochi-1",
                                             "tt-wan2.2",
                                             "tt-wan2.2-i2v",
                                             "tt-wan2.2-i2v-anisora",
                                             "tt-wan2.2-i2v-distill",
                                             "tt-wan2.2-i2v-lightning",
                                             "tt-wan2.2-i2v-lora"};
  EXPECT_EQ(supportedRunners(), expected);
}

TEST(DiTRegistry, MeshTableMatchesTheCheckedInTable) {
  // tests/unit/dit/dit_meshes.tsv is the table tests/video/python compares with
  // the Python server's ModelConfigs; this keeps the C++ side equal to it.
  std::map<std::string, std::pair<int, int>> expected;
  std::ifstream file(std::string(DIT_TEST_DATA_DIR) + "/dit_meshes.tsv");
  ASSERT_TRUE(file.good());
  for (std::string line; std::getline(file, line);) {
    if (line.empty() || line[0] == '#') continue;
    std::istringstream row(line);
    std::string runner, device;
    int rows = 0, cols = 0;
    ASSERT_TRUE(static_cast<bool>(row >> runner >> device >> rows >> cols))
        << line;
    expected[runner + " " + device] = {rows, cols};
  }
  std::map<std::string, std::pair<int, int>> actual;
  for (const auto& name : supportedRunners()) {
    RunnerConfig c;
    c.modelRunner = name;
    // Any device: find them by probing the known device names.
    for (const char* device :
         {"n150", "n300", "t3k", "galaxy", "bh-galaxy", "p150", "p150x4",
          "p150x8", "p300", "p300x2", "galaxy_quad"}) {
      c.device = device;
      try {
        const auto m = createModel(c);
        actual[name + " " + device] = {m->mesh().rows, m->mesh().cols};
      } catch (const std::invalid_argument&) {
      }
    }
  }
  EXPECT_EQ(actual, expected);
}

TEST(DiTRegistry, RefusesUnknownRunnerAndDevice) {
  expectRefused<std::invalid_argument>([] { make("tt-wan2.3"); },
                                       "has no model");
  expectRefused<std::invalid_argument>([] { make("tt-wan2.2", "galaxy_octa"); },
                                       "DEVICE");
  EXPECT_EQ(make("tt-wan2.2")->outputKind(), OutputKind::Video);
}

TEST(DiTRegistry, MeshEnvOverrideAndCheckpoint) {
  {
    EnvGuard guard("SP_MESH_4X32", "true");
    EXPECT_EQ(make("tt-wan2.2")->mesh(), (MeshShape{4, 32}));
  }
  EnvGuard dir("MODEL_WEIGHTS_DIR");
  EXPECT_EQ(make("tt-wan2.2")->checkpoint(),
            "Wan-AI/Wan2.2-T2V-A14B-Diffusers");
  RunnerConfig c;
  c.modelRunner = "tt-wan2.2";
  c.device = "t3k";
  c.modelWeightsPath = "/w";
  EXPECT_EQ(createModel(c)->checkpoint(), "/w");
  const fs::path tmp = fs::temp_directory_path() / "dit-weights-test";
  fs::create_directories(tmp);
  std::ofstream(tmp / "x") << "1";
  ::setenv("MODEL_WEIGHTS_DIR", tmp.c_str(), 1);
  c.modelRunner = "tt-wan2.2";
  EXPECT_EQ(createModel(c)->checkpoint(), tmp.string());
  fs::remove_all(tmp);
}

TEST(DiTRegistry, TracedFollowsEnvAndModelDefault) {
  EnvGuard unset("TT_VIDEO_TRACED");
  // The Python server traces everywhere; here a T3K runs Wan2.2 untraced by
  // default because traced output is noise there.
  EXPECT_FALSE(make("tt-wan2.2", "t3k")->traced());
  EXPECT_FALSE(make("tt-wan2.2-i2v", "t3k")->traced());
  EXPECT_TRUE(make("tt-wan2.2", "galaxy")->traced());
  ::setenv("TT_VIDEO_TRACED", "1", 1);
  EXPECT_TRUE(make("tt-wan2.2", "t3k")->traced());  // an explicit setting wins
  ::setenv("TT_VIDEO_TRACED", "0", 1);
  EXPECT_FALSE(make("tt-wan2.2", "galaxy")->traced());
}

// -- Wan2.2 -----------------------------------------------------------------

TEST(DiTWan, CallMatchesThePythonServer) {
  EnvGuard unset("TT_VIDEO_TRACED");
  const auto model = make("tt-wan2.2");
  Json::Value call = model->buildCall(request(R"({"prompt":"a cat"})"));
  Json::Value expected;
  expected["prompts"].append("a cat");
  expected["num_inference_steps"] = 20;
  expected["guidance_scale"] = 4.0;
  expected["guidance_scale_2"] = 3.0;
  expected["seed"] = 0;
  expected["traced"] = false;  // Wan2.2 on a T3K is untraced by default
  EXPECT_EQ(call, expected);

  call = model->buildCall(request(
      R"({"prompt":"a","negative_prompt":"blurry","num_inference_steps":4,"seed":7})"));
  EXPECT_EQ(call["negative_prompts"][0].asString(), "blurry");
  EXPECT_EQ(call["num_inference_steps"].asInt(), 4);
  EXPECT_EQ(call["seed"].asInt(), 7);
  // An empty negative prompt is not passed.
  EXPECT_FALSE(
      model->buildCall(request(R"({"prompt":"a","negative_prompt":""})"))
          .isMember("negative_prompts"));
}

TEST(DiTWan, ResolutionAndDeviceParams) {
  const auto t3k = make("tt-wan2.2");
  const Json::Value o = t3k->adapterOptions({});
  EXPECT_EQ(o["height"].asInt(), 480);
  EXPECT_EQ(o["width"].asInt(), 832);
  EXPECT_EQ(make("tt-wan2.2", "galaxy")->adapterOptions({})["height"].asInt(),
            720);

  EXPECT_EQ(t3k->deviceParams({false}), DeviceParams{});
  EXPECT_TRUE(make("tt-wan2.2", "galaxy")->deviceParams({false}).ring);
  const DeviceParams bh = make("tt-wan2.2", "bh-galaxy")->deviceParams({true});
  EXPECT_TRUE(bh.ring && bh.relaxedInit);
  EXPECT_EQ(bh.traceRegionBytes, 125'000'000);
  EXPECT_EQ(bh.routerPayloadBytes, 8192);
  EXPECT_TRUE(make("tt-wan2.2", "p150x4")->deviceParams({true}).ring);
}

TEST(DiTWan, ImageConditionedModelsCheckAndForwardImagePrompts) {
  const auto model = make("tt-wan2.2-i2v");
  expectRefused<RequestError>(
      [&] { model->validate(request(R"({"prompt":"x"})")); }, "image_prompts");
  auto two = [&](int a, int b) {
    return request(std::string(R"({"prompt":"x","image_prompts":[{"image":")") +
                   testImg + R"(","frame_pos":)" + std::to_string(a) +
                   R"(},{"image":")" + testImg + R"(","frame_pos":)" +
                   std::to_string(b) + "}]}");
  };
  expectRefused<RequestError>([&] { model->validate(two(0, 0)); },
                              "duplicate frame_pos");
  expectRefused<RequestError>([&] { model->validate(two(0, 81)); },
                              "frame_pos must be in");
  model->validate(two(0, -1));
  const Json::Value call = model->buildCall(two(0, -1));
  EXPECT_EQ(call["image_prompts"][1]["frame_pos"].asInt(), -1);
  EXPECT_EQ(call["guidance_scale"].asDouble(), 3.5);
  // The warmup request carries an image.
  EXPECT_EQ(model->warmupRequest().imagePrompts.size(), 1u);
  EXPECT_TRUE(make("tt-wan2.2")->warmupRequest().imagePrompts.empty());
}

TEST(DiTWan, I2VA14BServesEverySizeOfItsMesh) {
  using Sizes = std::vector<std::pair<int, int>>;
  EXPECT_EQ(wan22I2VServedSizes({4, 8}, true),
            (Sizes{{1280, 720}, {720, 1280}, {832, 480}, {480, 832}}));
  EXPECT_EQ(wan22I2VServedSizes({4, 32}, true),
            (Sizes{{1280, 720}, {720, 1280}}));
  EXPECT_EQ(wan22I2VServedSizes({2, 2}, true), (Sizes{{832, 480}, {480, 832}}));
  EXPECT_EQ(wan22I2VServedSizes({4, 8}, false), (Sizes{{832, 480}}));
  EXPECT_TRUE(isBlackholeDevice("bh-galaxy"));
  EXPECT_TRUE(isBlackholeDevice("galaxy_quad"));
  EXPECT_TRUE(isBlackholeDevice("p150x4"));
  EXPECT_FALSE(isBlackholeDevice("galaxy"));
  EXPECT_FALSE(isBlackholeDevice("t3k"));

  EXPECT_THROW(make("tt-wan2.2-i2v", "galaxy")->deviceParams({true}),
               std::runtime_error);
  EXPECT_THROW(make("tt-wan2.2-i2v", "bh-galaxy")->deviceParams({false}),
               std::runtime_error);

  // The pipeline builds the policy's sizes itself; only the quad names them.
  const auto bh = make("tt-wan2.2-i2v", "bh-galaxy");
  const Json::Value options = bh->adapterOptions({true});
  EXPECT_FALSE(options.isMember("height") || options.isMember("width") ||
               options.isMember("resolutions"));
  const Json::Value quad =
      make("tt-wan2.2-i2v", "galaxy_quad")->adapterOptions({true});
  ASSERT_EQ(quad["resolutions"].size(), 2u);
  EXPECT_EQ(quad["resolutions"][1][0].asInt(), 720);
  EXPECT_EQ(quad["resolutions"][1][1].asInt(), 1280);

  const std::string image =
      std::string(R"([{"image":")") + testImg + R"(","frame_pos":0}])";
  const Json::Value call = bh->buildCall(
      request(R"({"prompt":"x","width":480,"height":832,"image_prompts":)" +
              image + "}"));
  EXPECT_EQ(call["width"].asInt(), 480);
  EXPECT_EQ(call["height"].asInt(), 832);
  EXPECT_EQ(call["flow_shift"].asDouble(), 5.0);
  EXPECT_FALSE(
      bh->buildCall(request(R"({"prompt":"x","image_prompts":)" + image + "}"))
          .isMember("width"));

  // One trace bucket per area: 720p and 480p.
  EXPECT_EQ(bh->deviceParams({true}).traceRegionBytes,
            2 * WAN22_TRACE_REGION_BYTES_PER_BUCKET);
  EXPECT_EQ(
      make("tt-wan2.2-i2v", "t3k")->deviceParams({false}).traceRegionBytes,
      std::nullopt);

  // Each size with and without a last frame.
  const auto runs = bh->warmupRequests({true});
  ASSERT_EQ(runs.size(), 8u);
  EXPECT_EQ(*runs[0].width, 1280);
  EXPECT_EQ(runs[0].imagePrompts.size(), 1u);
  ASSERT_EQ(runs[1].imagePrompts.size(), 2u);
  EXPECT_EQ(runs[1].imagePrompts[1].framePos, 80);
  EXPECT_EQ(*runs[7].height, 832);
  EXPECT_EQ(make("tt-wan2.2-i2v", "t3k")->warmupRequests({false}).size(), 2u);
}

TEST(DiTWanVariants, ServeEverySizeOfTheirMesh) {
  EnvGuard lora("LORA_HIGH_PATH", "/l/high.safetensors");
  const std::string image =
      std::string(R"([{"image":")") + testImg + R"(","frame_pos":0}])";
  for (const char* name : {"tt-wan2.2-i2v-anisora", "tt-wan2.2-i2v-distill",
                           "tt-wan2.2-i2v-lora", "tt-wan2.2-i2v-lightning"}) {
    const auto bh = make(name, "bh-galaxy");
    const Json::Value options = bh->adapterOptions({true});
    EXPECT_FALSE(options.isMember("height") || options.isMember("width") ||
                 options.isMember("resolutions"))
        << name;
    EXPECT_EQ(
        make(name, "galaxy_quad")->adapterOptions({true})["resolutions"].size(),
        2u)
        << name;
    const Json::Value call = bh->buildCall(
        request(R"({"prompt":"x","width":832,"height":480,"image_prompts":)" +
                image + "}"));
    EXPECT_EQ(call["width"].asInt(), 832) << name;
    EXPECT_EQ(call["height"].asInt(), 480) << name;
    EXPECT_FALSE(call.isMember("flow_shift")) << name;
    EXPECT_EQ(bh->warmupRequests({true}).size(), 8u) << name;
    EXPECT_EQ(make(name, "galaxy_quad")->warmupRequests({true}).size(), 4u)
        << name;
  }
}

TEST(DiTWanVariants, RejectSizesNotServedByTheMesh) {
  const auto bh = make("tt-wan2.2-i2v-lightning", "bh-galaxy");
  const auto quad = make("tt-wan2.2-i2v-lightning", "galaxy_quad");
  DiTRequest r = bh->warmupRequest();
  r.width = 832;
  r.height = 480;
  EXPECT_NO_THROW(bh->buildCall(r));
  expectRefused<RequestError>([&] { quad->buildCall(r); }, "832x480");

  // Both dimensions occur on this mesh, but not in this combination.
  r.height = 720;
  expectRefused<RequestError>([&] { bh->buildCall(r); }, "832x720");
  r.width = 1280;
  EXPECT_NO_THROW(quad->buildCall(r));

  r.width.reset();
  expectRefused<RequestError>([&] { bh->buildCall(r); },
                              "both width and height");
  r.height.reset();
  EXPECT_FALSE(bh->buildCall(r).isMember("width"));
}

TEST(DiTWan, FieldsThePipelineDoesNotReadAreIgnored) {
  const std::string extra =
      std::string(R"("image_prompts":[{"image":")") + testImg +
      R"(","frame_pos":0}],"references":{"images":[{"b64":"a"}]})";
  const auto t2v = make("tt-wan2.2");
  const DiTRequest r = request(R"({"prompt":"x",)" + extra + "}");
  t2v->validate(r);  // not refused
  const Json::Value call = t2v->buildCall(r);
  EXPECT_FALSE(call.isMember("image_prompts"));
  EXPECT_FALSE(call.isMember("references"));
  // The image-to-video runner takes the images and ignores the references.
  const auto i2v = make("tt-wan2.2-i2v");
  i2v->validate(r);
  const Json::Value i2vCall = i2v->buildCall(r);
  EXPECT_EQ(i2vCall["image_prompts"].size(), 1u);
  EXPECT_FALSE(i2vCall.isMember("references"));
}

// -- Wan2.2 I2V fine-tunes --------------------------------------------------

TEST(DiTWanVariants, DifferInStepsGuidanceAndNegativePrompt) {
  const std::string body =
      std::string(R"({"prompt":"x","num_inference_steps":30,)") +
      R"("negative_prompt":"n","image_prompts":[{"image":")" + testImg +
      R"(","frame_pos":0}]})";
  Json::Value call =
      make("tt-wan2.2-i2v-anisora", "bh-galaxy")->buildCall(request(body));
  EXPECT_EQ(call["num_inference_steps"].asInt(), 8);
  EXPECT_EQ(call["guidance_scale"].asDouble(), 3.5);
  EXPECT_EQ(call["guidance_scale_2"].asDouble(), 3.5);
  EXPECT_EQ(call["negative_prompts"][0].asString(), "n");
  EXPECT_EQ(call["image_prompts"].size(), 1u);
  for (const char* name :
       {"tt-wan2.2-i2v-distill", "tt-wan2.2-i2v-lightning"}) {
    call = make(name, "bh-galaxy")->buildCall(request(body));
    EXPECT_EQ(call["num_inference_steps"].asInt(), 4) << name;
    EXPECT_EQ(call["guidance_scale"].asDouble(), 1.0) << name;
    EXPECT_EQ(call["guidance_scale_2"].asDouble(), 1.0) << name;
    EXPECT_FALSE(call.isMember("negative_prompts")) << name;
  }
  // LoRA keeps the request's steps and the shared guidance.
  call = make("tt-wan2.2-i2v-lora", "bh-galaxy")->buildCall(request(body));
  EXPECT_EQ(call["num_inference_steps"].asInt(), 30);
  EXPECT_EQ(call["guidance_scale"].asDouble(), 4.0);
  EXPECT_EQ(call["guidance_scale_2"].asDouble(), 3.0);
  EXPECT_EQ(call["negative_prompts"][0].asString(), "n");
}

TEST(DiTWanVariants, AreImageConditionedAndWarmUpLikePython) {
  for (const char* name : {"tt-wan2.2-i2v-anisora", "tt-wan2.2-i2v-distill",
                           "tt-wan2.2-i2v-lora", "tt-wan2.2-i2v-lightning"}) {
    const auto model = make(name, "bh-galaxy");
    expectRefused<RequestError>(
        [&] { model->validate(request(R"({"prompt":"x"})")); },
        "image_prompts");
    EXPECT_EQ(model->warmupRequest().imagePrompts.size(), 1u) << name;
  }
  EXPECT_EQ(make("tt-wan2.2-i2v-anisora", "bh-galaxy")->warmupRequest().prompt,
            "An anime girl smiling, soft lighting");
  EXPECT_EQ(make("tt-wan2.2-i2v-lora", "bh-galaxy")->warmupRequest().prompt,
            "A golden retriever running on a sandy beach");
  EXPECT_EQ(make("tt-wan2.2-i2v-distill", "bh-galaxy")->warmupRequest().prompt,
            "Sunrise on a beach");
  EXPECT_EQ(
      make("tt-wan2.2-i2v-lightning", "bh-galaxy")->warmupRequest().prompt,
      "Sunrise on a beach");
}

TEST(DiTWanVariants, RunOnBlackholeGalaxyMeshesOnly) {
  EnvGuard lora("LORA_HIGH_PATH", "/l/high.safetensors");
  for (const char* name : {"tt-wan2.2-i2v-anisora", "tt-wan2.2-i2v-distill",
                           "tt-wan2.2-i2v-lora", "tt-wan2.2-i2v-lightning"}) {
    EXPECT_EQ(make(name, "bh-galaxy")->mesh(), (MeshShape{4, 8})) << name;
    EXPECT_EQ(make(name, "galaxy_quad")->mesh(), (MeshShape{4, 32})) << name;
    expectRefused<std::invalid_argument>([&] { make(name, "t3k"); }, "DEVICE");
    expectRefused<std::invalid_argument>([&] { make(name, "galaxy"); },
                                         "DEVICE");
  }
}

TEST(DiTWanVariants, TraceRegionOfTheOptimizedTraces) {
  // AniSora and Distill need ~200 MB per size bucket for their fully
  // optimized trace; LoRA and Lightning keep the shared Wan2.2 default
  // (125 MB). The bh-galaxy serves two buckets (720p, 480p), the quad one.
  for (const char* name : {"tt-wan2.2-i2v-anisora", "tt-wan2.2-i2v-distill"}) {
    const DeviceParams bh = make(name, "bh-galaxy")->deviceParams({true});
    EXPECT_TRUE(bh.ring && bh.relaxedInit) << name;
    EXPECT_EQ(bh.traceRegionBytes, 2 * 200'000'000L) << name;
    EXPECT_EQ(bh.routerPayloadBytes, 8192) << name;
    EXPECT_EQ(make(name, "galaxy_quad")->deviceParams({true}).traceRegionBytes,
              200'000'000)
        << name;
  }
  for (const char* name : {"tt-wan2.2-i2v-lora", "tt-wan2.2-i2v-lightning"}) {
    EXPECT_EQ(make(name, "bh-galaxy")->deviceParams({true}).traceRegionBytes,
              2 * 125'000'000L)
        << name;
  }
}

TEST(DiTWanVariants, FastEncodeSwitchesAreDefaultsNotOverrides) {
  const auto anisora =
      make("tt-wan2.2-i2v-anisora", "bh-galaxy")->envDefaults();
  const auto distill =
      make("tt-wan2.2-i2v-distill", "bh-galaxy")->envDefaults();
  const std::vector<std::pair<std::string, std::string>> expectedAnisora = {
      {"WAN_ANISORA_FAST_VAE_ENCODER", "1"},
      {"WAN_ANISORA_ENCODER_T_OUT_1", "1"},
      {"WAN_ANISORA_ONDEVICE_COND", "1"}};
  const std::vector<std::pair<std::string, std::string>> expectedDistill = {
      {"WAN_DISTILL_FAST_VAE_ENCODER", "1"},
      {"WAN_DISTILL_ENCODER_T_OUT_1", "1"},
      {"WAN_DISTILL_ONDEVICE_COND", "1"}};
  EXPECT_EQ(anisora, expectedAnisora);
  EXPECT_EQ(distill, expectedDistill);
  EXPECT_TRUE(make("tt-wan2.2-i2v-lora", "bh-galaxy")->envDefaults().empty());
  EXPECT_TRUE(
      make("tt-wan2.2-i2v-lightning", "bh-galaxy")->envDefaults().empty());
}

TEST(DiTWanVariants, LoraAndLightningOptions) {
  EnvGuard high("LORA_HIGH_PATH", "/l/high.safetensors");
  EnvGuard low("LORA_LOW_PATH");
  const Json::Value o =
      make("tt-wan2.2-i2v-lora", "bh-galaxy")->adapterOptions({});
  EXPECT_EQ(o["lora_high"].asString(), "/l/high.safetensors");
  EXPECT_FALSE(o.isMember("lora_low"));
  EXPECT_FALSE(o.isMember("download_repo"));
  const Json::Value l =
      make("tt-wan2.2-i2v-lightning", "bh-galaxy")->adapterOptions({});
  EXPECT_EQ(l["lora_high"].asString(), "/l/high.safetensors");
  EXPECT_EQ(l["boundary_ratio"].asDouble(), 0.875);
  EXPECT_FALSE(l["cfg_enabled"].asBool());
  EXPECT_EQ(l["download_repo"].asString(), "lightx2v/Wan2.2-Lightning");
  EXPECT_EQ(l["download_high"].asString(),
            "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/"
            "high_noise_model.safetensors");
  EXPECT_EQ(
      l["download_low"].asString(),
      "Wan2.2-I2V-A14B-4steps-lora-rank64-Seko-V1/low_noise_model.safetensors");
  // Without the env, no path is passed: the adapter downloads Lightning's.
  EnvGuard none("LORA_HIGH_PATH");
  EXPECT_FALSE(make("tt-wan2.2-i2v-lightning", "bh-galaxy")
                   ->adapterOptions({})
                   .isMember("lora_high"));
}

TEST(DiTWanVariants, LoraRefusesToStartWithoutAnAdapterSource) {
  EnvGuard high("LORA_HIGH_PATH");
  EnvGuard low("LORA_LOW_PATH");
  EnvGuard noRepo("LORA_DOWNLOAD_REPO");
  EnvGuard noLowFile("LORA_DOWNLOAD_LOW");
  EXPECT_THROW(make("tt-wan2.2-i2v-lora", "bh-galaxy")->adapterOptions({}),
               std::runtime_error);
  {
    // A repo without both file names is no adapter source.
    EnvGuard repo("LORA_DOWNLOAD_REPO", "org/adapters");
    EnvGuard highFile("LORA_DOWNLOAD_HIGH", "high.safetensors");
    EXPECT_THROW(make("tt-wan2.2-i2v-lora", "bh-galaxy")->adapterOptions({}),
                 std::runtime_error);
    EnvGuard lowFile("LORA_DOWNLOAD_LOW", "low.safetensors");
    const Json::Value d =
        make("tt-wan2.2-i2v-lora", "bh-galaxy")->adapterOptions({});
    EXPECT_EQ(d["download_repo"].asString(), "org/adapters");
    EXPECT_EQ(d["download_high"].asString(), "high.safetensors");
    EXPECT_EQ(d["download_low"].asString(), "low.safetensors");
    EXPECT_FALSE(d.isMember("lora_high") || d.isMember("lora_low"));

    EnvGuard onlyLow("LORA_LOW_PATH", "/l/low.safetensors");
    const Json::Value o =
        make("tt-wan2.2-i2v-lora", "bh-galaxy")->adapterOptions({});
    EXPECT_EQ(o["lora_low"].asString(), "/l/low.safetensors");
    EXPECT_FALSE(o.isMember("lora_high"));
    EXPECT_FALSE(o.isMember("download_repo"));
  }
}

// -- Mochi-1 ----------------------------------------------------------------

TEST(DiTMochi, CallMatchesThePythonServer) {
  const auto model = make("tt-mochi-1");
  Json::Value expected;
  expected["prompts"].append("x");
  expected["negative_prompts"].append("");
  expected["num_inference_steps"] = 5;
  expected["guidance_scale"] = 3.5;
  expected["seed"] = 2;
  EXPECT_EQ(model->buildCall(
                request(R"({"prompt":"x","num_inference_steps":5,"seed":2})")),
            expected);

  const Json::Value call =
      model->buildCall(request(R"({"prompt":"x","negative_prompt":"blurry"})"));
  EXPECT_EQ(call["negative_prompts"][0].asString(), "blurry");
  EXPECT_EQ(call["num_inference_steps"].asInt(), 20);
}

TEST(DiTMochi, CheckpointIsTheRepoUnlessWeightsAreGivenAndNoFabricIsSet) {
  RunnerConfig c;
  c.modelRunner = "tt-mochi-1";
  c.device = "galaxy";
  EXPECT_EQ(createModel(c)->checkpoint(), "genmo/mochi-1-preview");
  c.modelWeightsPath = "/w";
  const auto model = createModel(c);
  EXPECT_EQ(model->checkpoint(), "/w");
  EXPECT_EQ(model->adapterOptions({})["checkpoint"].asString(), "/w");
  EXPECT_EQ(model->mesh(), (MeshShape{4, 8}));
  EXPECT_EQ(model->deviceParams({true}), DeviceParams{});
  EXPECT_EQ(model->outputKind(), OutputKind::Video);
}

// -- LTX-2.3 ----------------------------------------------------------------

TEST(DiTLtx, CallNamesTheOutputFileAndFixesTheShape) {
  EnvGuard unset("TT_VIDEO_TRACED");
  const auto ltx = make("tt-ltx-2.3-distilled", "galaxy");
  const Json::Value call = ltx->buildCall(
      request(R"({"prompt":"x","seed":4,"num_inference_steps":2})"));
  EXPECT_EQ(call["prompt"].asString(), "x");
  EXPECT_EQ(call["num_frames"].asInt(), 153);
  EXPECT_EQ(call["height"].asInt(), 1088);
  EXPECT_EQ(call["width"].asInt(), 1920);
  EXPECT_EQ(call["fps"].asDouble(), 25.0);
  EXPECT_EQ(call["seed"].asInt(), 4);
  EXPECT_FALSE(call.isMember("num_inference_steps"));
  const std::string out = call["output_path"].asString();
  EXPECT_EQ(out.rfind("/tmp/dit-test-unused/", 0), 0u) << out;
  EXPECT_EQ(out.substr(out.size() - 4), ".mp4");
  // Every call writes its own file.
  EXPECT_NE(ltx->buildCall(request(R"({"prompt":"x"})"))["output_path"],
            call["output_path"]);
  EXPECT_EQ(ltx->fps(request(R"({"prompt":"x"})")), 25.0);
  EXPECT_EQ(ltxSnapNumFrames(150), 153);
  EXPECT_EQ(ltxSnapNumFrames(0), 1);
}

TEST(DiTLtx, OptionsAndDeviceParams) {
  EnvGuard unset("TT_VIDEO_TRACED");
  const auto ltx = make("tt-ltx-2.3-distilled", "bh-galaxy");
  EXPECT_EQ(ltx->mesh(), (MeshShape{4, 8}));
  const Json::Value o = ltx->adapterOptions({});
  EXPECT_EQ(o["checkpoint"].asString(),
            "Lightricks/LTX-2.3:ltx-2.3-22b-distilled-1.1.safetensors");
  EXPECT_TRUE(o["traced"].asBool());
  EXPECT_EQ(o["num_frames"].asInt(), 153);
  EXPECT_EQ(o["height"].asInt(), 1088);
  EXPECT_EQ(o["width"].asInt(), 1920);
  EXPECT_EQ(o["fps"].asDouble(), 25.0);

  const DeviceParams bh = ltx->deviceParams({true});
  EXPECT_TRUE(bh.ring && bh.relaxedInit);
  EXPECT_EQ(bh.routerPayloadBytes, 8192);
  EXPECT_EQ(bh.l1SmallBytes, 32768);
  EXPECT_EQ(bh.traceRegionBytes, 500'000'000);

  // Without a trace there is no trace region of its own.
  ::setenv("TT_VIDEO_TRACED", "0", 1);
  const auto untraced = make("tt-ltx-2.3-distilled", "galaxy");
  EXPECT_FALSE(untraced->adapterOptions({})["traced"].asBool());
  EXPECT_FALSE(untraced->deviceParams({false}).traceRegionBytes.has_value());
  EXPECT_EQ(untraced->deviceParams({false}).l1SmallBytes, 32768);
}

TEST(DiTLtx, OnlyTheGalaxyRingIsServed) {
  expectRefused<std::invalid_argument>(
      [] { make("tt-ltx-2.3-distilled", "t3k"); }, "DEVICE");
  expectRefused<std::invalid_argument>(
      [] { make("tt-ltx-2.3-distilled", "galaxy_quad"); }, "DEVICE");
}

TEST(DiTLtx, RefusesOtherShapes) {
  const auto ltx = make("tt-ltx-2.3-distilled", "galaxy");
  // The served shape, and what the server fills in by default, is accepted.
  ltx->validate(
      request(R"({"prompt":"x","duration":6.12,"num_inference_steps":20})"));
  ltx->validate(
      request(R"({"prompt":"x","duration":6,"fps":25,"aspect_ratio":"16:9"})"));
  ltx->validate(
      request(R"({"prompt":"x","num_frames":153,"height":1088,"width":1920})"));
  ltx->validate(ltx->warmupRequest());
  for (const auto& [body, part] :
       std::vector<std::pair<std::string, std::string>>{
           {R"({"prompt":"x","height":720})", "height=720"},
           {R"({"prompt":"x","width":1280})", "width=1280"},
           {R"({"prompt":"x","fps":24})", "fps="},
           {R"({"prompt":"x","num_frames":81})", "num_frames=81"},
           {R"({"prompt":"x","duration":4})", "num_frames=97"},
           {R"({"prompt":"x","aspect_ratio":"9:16"})", "aspect_ratio=9:16"},
           {R"({"prompt":"x","duration":6.12,"num_frames":145})",
            "contradicts"}}) {
    expectRefused<RequestError>([&] { ltx->validate(request(body)); }, part);
  }
}

TEST(DiTRequestTest, ConvertsAServerRequestFieldByField) {
  const Json::Value json = [] {
    Json::Value j;
    j["prompt"] = "a ball";
    j["negative_prompt"] = "blur";
    j["num_inference_steps"] = 8;
    j["seed"] = 7;
    j["aspect_ratio"] = "16:9";
    j["height"] = 480;
    j["width"] = 832;
    j["fps"] = 16.5;
    j["duration"] = 2.5;
    j["num_frames"] = 33;
    j["image_prompts"][0]["image"] = "aW1n";
    j["image_prompts"][0]["frame_pos"] = -1;
    j["references"]["images"][0]["b64"] = "cmVm";
    return j;
  }();
  const auto server = tt::domain::VideoGenerateRequest::fromJson(json, 42);
  const DiTRequest direct = tt::runtime::toDiTRequest(server);
  // Same result as the request going through its JSON and being parsed again.
  Json::Value viaJson = server.toJson();
  viaJson["task_id"] = "42";
  EXPECT_EQ(direct.toJson(), DiTRequest::fromJson(viaJson).toJson());
  EXPECT_EQ(direct.taskId, "42");
  EXPECT_EQ(direct.imagePrompts.at(0).framePos, -1);
  EXPECT_EQ(direct.imagePrompts.at(0).image, "aW1n");
  EXPECT_EQ(direct.references["images"][0]["b64"].asString(), "cmVm");
  // A minimal request leaves the optional fields unset.
  Json::Value minimalJson;
  minimalJson["prompt"] = "x";
  const auto minimal =
      tt::domain::VideoGenerateRequest::fromJson(minimalJson, 1);
  const DiTRequest bare = tt::runtime::toDiTRequest(minimal);
  EXPECT_FALSE(bare.seed.has_value());
  EXPECT_TRUE(bare.imagePrompts.empty());
  EXPECT_FALSE(bare.references.isObject());
}

TEST(DiTRequestTest, RoundTripAndRefusals) {
  const DiTRequest r =
      request(std::string(R"({"prompt":"x","task_id":5,"unknown":1,)") +
              R"("image_prompts":[{"image":"a","frame_pos":-1}]})");
  EXPECT_EQ(r.taskId, "5");
  EXPECT_EQ(r.imagePrompts[0].framePos, -1);
  const DiTRequest again = DiTRequest::fromJson(r.toJson());
  EXPECT_EQ(again.toJson(), r.toJson());
  Json::Value none;
  none["seed"] = 1;
  expectRefused<RequestError>([&] { DiTRequest::fromJson(none); }, "prompt");
}

// -- export -----------------------------------------------------------------

namespace {

bool haveFfmpeg() { return ::system("ffmpeg -version > /dev/null 2>&1") == 0; }

std::string slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

struct TempDir {
  fs::path path = fs::temp_directory_path() / ("dit-export-" + uuid4());
  TempDir() { fs::create_directories(path); }
  ~TempDir() { fs::remove_all(path); }
};

}  // namespace

TEST(DiTExport, EncodeArgsMatchThePythonCommand) {
  const auto a = encodeArgs(832, 480, 16, 23, "ultrafast", "/o.mp4");
  const std::string joined = [&] {
    std::string s;
    for (const auto& x : a) s += x + " ";
    return s;
  }();
  EXPECT_NE(joined.find("-s 832x480 -pix_fmt rgb24 -r 16 -i -"),
            std::string::npos);
  EXPECT_NE(joined.find("-c:v libx264 -crf 23 -pix_fmt yuv420p -tune film "
                        "-profile:v high -level 4.2"),
            std::string::npos);
  EXPECT_NE(joined.find("-preset ultrafast -movflags +faststart /o.mp4"),
            std::string::npos);
  const auto lossless = encodeArgs(64, 64, 16, 0, "", "/o.mp4");
  EXPECT_NE(std::find(lossless.begin(), lossless.end(), "yuv444p"),
            lossless.end());
  EXPECT_EQ(std::find(lossless.begin(), lossless.end(), "-preset"),
            lossless.end());
}

TEST(DiTExport, WritesAFaststartMp4FromFloatFrames) {
  if (!haveFfmpeg()) GTEST_SKIP() << "ffmpeg not on PATH";
  TempDir dir;
  std::vector<float> frames(1 * 9 * 64 * 96 * 3);
  for (size_t i = 0; i < frames.size(); ++i) frames[i] = (i % 251) / 250.0f;
  ArrayView v;
  v.data = frames.data();
  v.shape = {1, 9, 64, 96, 3};
  v.dtype = DType::F32;
  const std::string path = exportMp4(v, 16, dir.path.string());
  EXPECT_EQ(fs::path(path).parent_path(), dir.path);
  const std::string data = slurp(path);
  ASSERT_NE(data.find("moov"), std::string::npos);
  EXPECT_LT(data.find("moov"), data.find("mdat"));
}

TEST(DiTExport, GreyAndRgbaFramesAreAccepted) {
  if (!haveFfmpeg()) GTEST_SKIP() << "ffmpeg not on PATH";
  TempDir dir;
  for (int channels : {1, 4}) {
    std::vector<uint8_t> frames(4 * 32 * 32 * channels, 100);
    ArrayView v{
        frames.data(), {4, 32, 32, static_cast<size_t>(channels)}, DType::U8};
    EXPECT_NO_THROW(exportMp4(v, 8, dir.path.string())) << channels;
  }
  ArrayView bad{nullptr, {4, 32, 32}, DType::U8};
  EXPECT_THROW(exportMp4(bad, 8, dir.path.string()), std::runtime_error);
}

namespace {

size_t openFds() {
  size_t n = 0;
  for (const auto& e : fs::directory_iterator("/proc/self/fd")) {
    (void)e;
    ++n;
  }
  return n;
}

size_t ffmpegErrFiles() {
  size_t n = 0;
  for (const auto& e : fs::directory_iterator("/tmp")) {
    if (e.path().filename().string().rfind("tt-ffmpeg-err-", 0) == 0) ++n;
  }
  return n;
}

}  // namespace

TEST(DiTExport, Uint8RgbGoesOutUnchangedAndMatchesTheConvertedPath) {
  if (!haveFfmpeg()) GTEST_SKIP() << "ffmpeg not on PATH";
  TempDir dir;
  const size_t n = 5, h = 32, w = 48;
  std::vector<uint8_t> bytes(n * h * w * 3);
  std::vector<double> doubles(bytes.size());
  for (size_t i = 0; i < bytes.size(); ++i) {
    bytes[i] = static_cast<uint8_t>((i * 7) % 256);
    doubles[i] = bytes[i];  // max > 1, so the float path does not rescale
  }
  const std::string fast =
      exportMp4({bytes.data(), {n, h, w, 3}, DType::U8}, 8, dir.path.string());
  const std::string general = exportMp4(
      {doubles.data(), {n, h, w, 3}, DType::F64}, 8, dir.path.string());
  EXPECT_EQ(slurp(fast), slurp(general));
}

TEST(DiTExport, AFailedEncodeLeavesNoFileDescriptorTempFileOrOutput) {
  if (!haveFfmpeg()) GTEST_SKIP() << "ffmpeg not on PATH";
  TempDir dir;
  // ffmpeg refuses the preset at start-up and stops reading its input while
  // frames are still being written: the write fails with EPIPE (SIGPIPE must
  // not kill this process) and the failure is an error, not a hang.
  EnvGuard preset("TT_VIDEO_EXPORT_PRESET", "no-such-preset");
  std::vector<uint8_t> frames(40 * 128 * 128 * 3, 9);
  const size_t fds = openFds(), errs = ffmpegErrFiles();
  for (int i = 0; i < 3; ++i) {
    EXPECT_THROW(exportMp4({frames.data(), {40, 128, 128, 3}, DType::U8}, 8,
                           dir.path.string()),
                 std::runtime_error);
  }
  EXPECT_EQ(openFds(), fds) << "descriptors leaked by failed exports";
  EXPECT_EQ(ffmpegErrFiles(), errs) << "ffmpeg stderr temp files left behind";
  EXPECT_TRUE(fs::is_empty(dir.path)) << "partial output left behind";
}

namespace {

/** A script called `ffmpeg`, first on PATH while this object lives. */
struct FakeFfmpeg {
  TempDir dir;
  std::string oldPath;
  explicit FakeFfmpeg(const std::string& script) {
    const char* path = ::getenv("PATH");
    oldPath = path ? path : "";
    const fs::path file = dir.path / "ffmpeg";
    std::ofstream(file) << script;
    fs::permissions(file, fs::perms::owner_all);
    ::setenv("PATH", (dir.path.string() + ":" + oldPath).c_str(), 1);
  }
  ~FakeFfmpeg() { ::setenv("PATH", oldPath.c_str(), 1); }
};

}  // namespace

TEST(DiTExport, FfmpegDoesNotInheritTheServersDescriptors) {
  // Reads its input to the end, then reports whether a descriptor the server
  // left open without O_CLOEXEC (a socket, a device) reached this process.
  FakeFfmpeg fake(
      "#!/bin/sh\n"
      "cat > /dev/null\n"
      "if [ -e \"/proc/$$/fd/$TT_TEST_FD\" ]; then echo leaked; "
      "else echo closed; fi > \"$TT_TEST_OUT\"\n");
  TempDir dir;
  const int inherited = ::open("/dev/null", O_RDONLY);
  ASSERT_GE(inherited, 3);
  const std::string report = (dir.path / "report").string();
  EnvGuard fdVar("TT_TEST_FD", std::to_string(inherited).c_str());
  EnvGuard outVar("TT_TEST_OUT", report.c_str());
  std::vector<uint8_t> frames(2 * 32 * 32 * 3, 9);
  EXPECT_NO_THROW(exportMp4({frames.data(), {2, 32, 32, 3}, DType::U8}, 8,
                            dir.path.string()));
  ::close(inherited);
  EXPECT_EQ(slurp(report), "closed\n");
}

TEST(DiTExport, AnFfmpegThatCannotBeStartedSaysWhy) {
  FakeFfmpeg fake("#!/no/such/interpreter\n");
  TempDir dir;
  std::vector<uint8_t> frames(2 * 32 * 32 * 3, 9);
  expectRefused<std::runtime_error>(
      [&] {
        exportMp4({frames.data(), {2, 32, 32, 3}, DType::U8}, 8,
                  dir.path.string());
      },
      "cannot start ffmpeg: No such file or directory");
  EXPECT_TRUE(fs::is_empty(dir.path)) << "partial output left behind";
}

TEST(DiTExport, ExportDoesNotChangeTheSigpipeDisposition) {
  if (!haveFfmpeg()) GTEST_SKIP() << "ffmpeg not on PATH";
  struct sigaction before{};
  ::sigaction(SIGPIPE, nullptr, &before);
  TempDir dir;
  std::vector<uint8_t> frames(2 * 32 * 32 * 3, 9);
  exportMp4({frames.data(), {2, 32, 32, 3}, DType::U8}, 8, dir.path.string());
  struct sigaction after{};
  ::sigaction(SIGPIPE, nullptr, &after);
  EXPECT_EQ(before.sa_handler, after.sa_handler);
}

TEST(DiTExport, WavHasTheRiffHeaderAndPcm) {
  TempDir dir;
  std::vector<float> audio = {0.0f, 1.0f, -1.0f,
                              2.0f};  // 2 channels x 2 samples
  ArrayView v{audio.data(), {2, 2}, DType::F32};
  const std::string path = (dir.path / "a.wav").string();
  writeWav(v, 16000, path);
  const std::string data = slurp(path);
  ASSERT_EQ(data.size(), 44u + 8u);
  EXPECT_EQ(data.substr(0, 4), "RIFF");
  EXPECT_EQ(data.substr(8, 8), "WAVEfmt ");
  const int16_t* pcm = reinterpret_cast<const int16_t*>(data.data() + 44);
  EXPECT_EQ(pcm[0], 0);       // channel 0, sample 0
  EXPECT_EQ(pcm[1], -32767);  // channel 1, sample 0 (-1.0, 2.0 clipped below)
  EXPECT_EQ(pcm[2], 32767);   // channel 0, sample 1
  EXPECT_EQ(pcm[3], 32767);   // channel 1, sample 1 clipped from 2.0
}

TEST(DiTExport, MuxesAnAacSoundtrackAndLeavesNoTempFiles) {
  if (!haveFfmpeg()) GTEST_SKIP() << "ffmpeg not on PATH";
  TempDir dir;
  std::vector<float> frames(8 * 64 * 96 * 3, 0.0f);
  std::vector<float> audio(2 * 16000, 0.0f);
  AudioVideo av;
  av.frames = {frames.data(), {8, 64, 96, 3}, DType::F32};
  av.audio = {audio.data(), {2, 16000}, DType::F32};
  av.fps = 16;
  const std::string path = exportMp4WithAudio(av, dir.path.string());
  int files = 0;
  for (const auto& e : fs::directory_iterator(dir.path)) {
    ++files;
    EXPECT_EQ(e.path().string(), path);
  }
  EXPECT_EQ(files, 1);
  EXPECT_NE(slurp(path).find("mp4a"), std::string::npos);  // an audio track
}

// -- multihost --------------------------------------------------------------

namespace {

struct FakeComm : Comm {
  std::vector<std::string> sent;
  std::vector<std::string> inbox;
  int barriers = 0;
  bool failBroadcast = false;
  bool failCollect = false;
  void broadcast(const std::string& m) override {
    if (failBroadcast) throw std::runtime_error("mpi down");
    sent.push_back(m);
  }
  std::string receive() override {
    std::string m = inbox.front();
    inbox.erase(inbox.begin());
    return m;
  }
  void barrier() override { ++barriers; }
  std::vector<std::string> replies;      // what followers send rank 0
  std::vector<std::string> sentReplies;  // what this (follower) rank replied
  void reply(const std::string& m) override { sentReplies.push_back(m); }
  std::vector<std::string> collectReplies() override {
    if (failCollect) throw std::runtime_error("mpi down while collecting");
    return replies;
  }
};

struct StubRunner : IDiTRunner {
  std::vector<std::string>* events;
  std::runtime_error* failure = nullptr;
  bool requestError = false;
  bool exportError = false;
  bool closeFails = false;
  explicit StubRunner(std::vector<std::string>* e) : events(e) {}
  void validate(const DiTRequest& r) override {
    events->push_back("validate " + r.prompt);
    if (r.prompt == "invalid") throw RequestError("refused up front");
  }
  void openDevice() override { events->push_back("open"); }
  void warmup() override { events->push_back("warmup"); }
  DiTResult generate(const DiTRequest& r) override {
    events->push_back("generate " + r.prompt);
    if (requestError) throw RequestError("refused");
    if (exportError) throw ExportError("disk full");
    if (failure) throw *failure;
    DiTResult out;
    out.path = "/tmp/x.mp4";
    return out;
  }
  void infer(const DiTRequest& r) override {
    events->push_back("infer " + r.prompt);
    if (r.prompt == "bad") throw RequestError("refused");
  }
  void close() override {
    events->push_back("close");
    if (closeFails) throw std::runtime_error("close failed");
  }
  std::string deviceFailure;  // checkDevice throws this when not empty
  void checkDevice(int seed) override {
    events->push_back("check " + std::to_string(seed));
    if (!deviceFailure.empty()) throw std::runtime_error(deviceFailure);
  }
};

DiTRequest prompt(const std::string& p) {
  DiTRequest r;
  r.prompt = p;
  r.seed = 1;
  return r;
}

}  // namespace

TEST(DiTMultihost, MessagesRoundTrip) {
  const DiTRequest r = decodeRun(encodeRun(prompt("p")));
  EXPECT_EQ(r.prompt, "p");
  EXPECT_EQ(*r.seed, 1);
  EXPECT_TRUE(isShutdown(encodeShutdown()));
  EXPECT_THROW(decodeRun("garbage"), std::invalid_argument);
}

TEST(DiTMultihost, LockstepBroadcastsBeforeRunningAndShutsFollowersDown) {
  std::vector<std::string> events;
  auto comm = std::make_shared<FakeComm>();
  LockstepRunner lockstep(std::make_unique<StubRunner>(&events), comm);
  lockstep.warmup();
  EXPECT_EQ(comm->barriers, 1);
  EXPECT_EQ(lockstep.generate(prompt("p")).path, "/tmp/x.mp4");
  ASSERT_EQ(comm->sent.size(), 1u);
  EXPECT_EQ(decodeRun(comm->sent[0]).prompt, "p");
  lockstep.close();
  EXPECT_TRUE(isShutdown(comm->sent.back()));
  EXPECT_EQ(events.back(), "close");
}

TEST(DiTMultihost, ARefusedRequestIsAnErrorAndOthersEndTheJob) {
  std::vector<std::string> events, fatal;
  auto comm = std::make_shared<FakeComm>();
  auto stub = std::make_unique<StubRunner>(&events);
  stub->requestError = true;
  LockstepRunner refused(std::move(stub), comm,
                         [&](const std::string& r) { fatal.push_back(r); });
  EXPECT_THROW(refused.generate(prompt("p")), RequestError);
  EXPECT_TRUE(fatal.empty());

  std::runtime_error hang("hang");
  auto failing = std::make_unique<StubRunner>(&events);
  failing->failure = &hang;
  LockstepRunner broken(std::move(failing), comm,
                        [&](const std::string& r) { fatal.push_back(r); });
  EXPECT_THROW(broken.generate(prompt("p")), std::runtime_error);
  ASSERT_EQ(fatal.size(), 1u);
  EXPECT_NE(fatal[0].find("run failed"), std::string::npos);

  auto down = std::make_shared<FakeComm>();
  down->failBroadcast = true;
  LockstepRunner nobody(std::make_unique<StubRunner>(&events), down,
                        [&](const std::string& r) { fatal.push_back(r); });
  EXPECT_THROW(nobody.generate(prompt("p")), std::runtime_error);
  EXPECT_NE(fatal.back().find("broadcast"), std::string::npos);
}

TEST(DiTMultihost, ARequestRank0RefusesIsNeverSentToTheOtherRanks) {
  std::vector<std::string> events, fatal;
  auto comm = std::make_shared<FakeComm>();
  LockstepRunner lockstep(std::make_unique<StubRunner>(&events), comm,
                          [&](const std::string& r) { fatal.push_back(r); });
  EXPECT_THROW(lockstep.generate(prompt("invalid")), RequestError);
  EXPECT_TRUE(comm->sent.empty());
  EXPECT_TRUE(fatal.empty());
  for (const auto& e : events)
    EXPECT_EQ(e.rfind("generate", 0), std::string::npos);
}

TEST(DiTMultihost, AnExportFailureOnRank0DoesNotEndTheJob) {
  std::vector<std::string> events, fatal;
  auto comm = std::make_shared<FakeComm>();
  auto stub = std::make_unique<StubRunner>(&events);
  stub->exportError = true;
  LockstepRunner lockstep(std::move(stub), comm,
                          [&](const std::string& r) { fatal.push_back(r); });
  EXPECT_THROW(lockstep.generate(prompt("p")), ExportError);
  EXPECT_EQ(comm->sent.size(), 1u);  // the other ranks did run the request
  EXPECT_TRUE(fatal.empty());        // and every rank is still in step
}

TEST(DiTMultihost, FollowerMirrorsRank0UntilShutdown) {
  std::vector<std::string> events;
  auto comm = std::make_shared<FakeComm>();
  comm->inbox = {encodeRun(prompt("a")), encodeRun(prompt("bad")),
                 encodeRun(prompt("c")), encodeShutdown()};
  Follower follower(1, std::make_unique<StubRunner>(&events), comm);
  EXPECT_EQ(follower.run(), 0);
  const std::vector<std::string> expected = {"open",      "warmup",  "infer a",
                                             "infer bad", "infer c", "close"};
  EXPECT_EQ(events, expected);
  EXPECT_EQ(comm->barriers, 1);
}

TEST(DiTMultihost, FollowerReportsAFatalError) {
  std::vector<std::string> events;
  auto comm = std::make_shared<FakeComm>();
  comm->inbox = {"garbage"};
  Follower follower(1, std::make_unique<StubRunner>(&events), comm);
  EXPECT_EQ(follower.run(), 1);
  // The chips are released after a fatal error too.
  const std::vector<std::string> expected = {"open", "warmup", "close"};
  EXPECT_EQ(events, expected);
}

TEST(DiTMultihost, FollowerStillReportsTheFatalErrorWhenCloseFails) {
  std::vector<std::string> events;
  auto comm = std::make_shared<FakeComm>();
  comm->inbox = {"garbage"};
  auto runner = std::make_unique<StubRunner>(&events);
  runner->closeFails = true;
  Follower follower(1, std::move(runner), comm);
  EXPECT_EQ(follower.run(), 1);
  EXPECT_EQ(events.back(), "close");
}

TEST(DiTMultihost, CanaryMessagesRoundTrip) {
  const CanaryProbe deep = decodeCanary(encodeCanary(CanaryProbe{true, 42}));
  EXPECT_TRUE(deep.deep);
  EXPECT_EQ(deep.seed, 42);
  EXPECT_FALSE(decodeCanary(encodeCanary(CanaryProbe{false, 0})).deep);
  EXPECT_TRUE(isCanary(encodeCanary(CanaryProbe{})));
  EXPECT_FALSE(isCanary(encodeShutdown()));
  EXPECT_THROW(decodeCanary("CX1"), std::invalid_argument);
}

TEST(DiTMultihost, ShallowProbeNeedsEveryFollowerToAnswer) {
  std::vector<std::string> events;
  auto comm = std::make_shared<FakeComm>();
  comm->replies = {K_CANARY_OK, K_CANARY_OK};
  LockstepRunner lockstep(std::make_unique<StubRunner>(&events), comm);
  EXPECT_NO_THROW(lockstep.checkAlive());
  ASSERT_EQ(comm->sent.size(), 1u);
  EXPECT_FALSE(decodeCanary(comm->sent[0]).deep);
  EXPECT_TRUE(events.empty());  // rank 0's device is not touched

  comm->replies = {K_CANARY_OK, "busy elsewhere"};
  try {
    lockstep.checkAlive();
    FAIL() << "a follower that did not answer ok must fail the probe";
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string(e.what()).find("rank 2: busy elsewhere"),
              std::string::npos);
  }
}

TEST(DiTMultihost, FailedCollectOfProbeRepliesIsFatal) {
  std::vector<std::string> events;
  auto comm = std::make_shared<FakeComm>();
  comm->failCollect = true;
  std::string fatal;
  LockstepRunner lockstep(std::make_unique<StubRunner>(&events), comm,
                          [&fatal](const std::string& why) { fatal = why; });
  EXPECT_THROW(lockstep.checkAlive(), std::runtime_error);
  EXPECT_NE(fatal.find("collecting the replies"), std::string::npos);
}

TEST(DiTMultihost, DeepProbeRunsOnEveryRankWithOneSeed) {
  std::vector<std::string> events;
  auto comm = std::make_shared<FakeComm>();
  comm->replies = {K_CANARY_OK};
  auto stub = std::make_unique<StubRunner>(&events);
  StubRunner* rank0 = stub.get();
  LockstepRunner lockstep(std::move(stub), comm);
  EXPECT_NO_THROW(lockstep.checkDevice(7));
  EXPECT_EQ(decodeCanary(comm->sent.back()).seed, 7);
  EXPECT_EQ(events.back(), "check 7");

  // Rank 0 fails and a follower fails: both are reported, and the replies are
  // still collected (the followers stay in step).
  rank0->deviceFailure = "wrong result on chip(s) [1] of 8";
  comm->replies = {"wrong result on chip(s) [5] of 8"};
  try {
    lockstep.checkDevice(8);
    FAIL() << "a wrong chip must fail the probe";
  } catch (const std::runtime_error& e) {
    const std::string what = e.what();
    EXPECT_NE(what.find("rank 0: wrong result on chip(s) [1]"),
              std::string::npos);
    EXPECT_NE(what.find("rank 1: wrong result on chip(s) [5]"),
              std::string::npos);
  }
}

TEST(DiTMultihost, FollowerAnswersCanaryProbes) {
  std::vector<std::string> events;
  auto comm = std::make_shared<FakeComm>();
  comm->inbox = {encodeCanary(CanaryProbe{false, 0}),
                 encodeCanary(CanaryProbe{true, 3}), encodeRun(prompt("a")),
                 encodeCanary(CanaryProbe{true, 4}), encodeShutdown()};
  auto stub = std::make_unique<StubRunner>(&events);
  stub->deviceFailure = "";
  Follower follower(1, std::move(stub), comm);
  EXPECT_EQ(follower.run(), 0);
  const std::vector<std::string> expected = {"open",    "warmup",  "check 3",
                                             "infer a", "check 4", "close"};
  EXPECT_EQ(events, expected);
  const std::vector<std::string> replies = {K_CANARY_OK, K_CANARY_OK,
                                            K_CANARY_OK};
  EXPECT_EQ(comm->sentReplies, replies);
}

TEST(DiTMultihost, FollowerReportsAFailedDeviceCheck) {
  std::vector<std::string> events;
  auto comm = std::make_shared<FakeComm>();
  comm->inbox = {encodeCanary(CanaryProbe{true, 1}), encodeShutdown()};
  auto stub = std::make_unique<StubRunner>(&events);
  stub->deviceFailure = "wrong result on chip(s) [2] of 8";
  Follower follower(1, std::move(stub), comm);
  EXPECT_EQ(follower.run(), 0);  // a failed check does not end the job
  ASSERT_EQ(comm->sentReplies.size(), 1u);
  EXPECT_EQ(comm->sentReplies[0], "wrong result on chip(s) [2] of 8");
}

// -- MiniMax-H3 -------------------------------------------------------------

TEST(DiTMiniMax, CallResolvesShapeAndFixesSteps) {
  const auto model = make("tt-minimax-h3-fl2va", "galaxy");
  const Json::Value call = model->buildCall(request(
      R"({"prompt":"x","aspect_ratio":"9:16","duration":6,"num_inference_steps":4})"));
  EXPECT_EQ(call["num_frames"].asInt(), 158);  // 6 s: 144 frames -> 17n + 5
  EXPECT_EQ(call["aspect_ratio"][0].asInt(), 9);
  EXPECT_EQ(call["num_inference_steps"].asInt(),
            50);  // the client value is ignored
  EXPECT_TRUE(call["height"].isNull());
  EXPECT_EQ(
      model->buildCall(request(R"({"prompt":"x"})"))["num_frames"].asInt(),
      124);
  EXPECT_FALSE(model->runsWarmupRequest());
  expectRefused<RequestError>(
      [&] {
        model->buildCall(request(R"({"prompt":"x","aspect_ratio":"7:5"})"));
      },
      "not served");
  expectRefused<RequestError>(
      [&] { model->buildCall(request(R"({"prompt":"x","duration":3})")); },
      "whole number of seconds");
}

TEST(DiTMiniMax, DeviceParamsFollowThePreset) {
  const auto model = make("tt-minimax-h3-fl2va", "galaxy");
  HostEnv host;
  host.minimaxPreset = [](MeshShape) { return MiniMaxPreset{true, true}; };
  EnvGuard trace("MINIMAX_H3_TRACE_DENOISE");
  DeviceParams p = model->deviceParams(host);
  EXPECT_TRUE(p.ring);
  EXPECT_EQ(p.routerPayloadBytes, 4096);
  EXPECT_EQ(p.l1SmallBytes, 32768);
  EXPECT_EQ(p.traceRegionBytes, 1'175'000'000);
  host.blackhole = true;
  EXPECT_EQ(model->deviceParams(host).l1SmallBytes, 65536);
  host.minimaxPreset = [](MeshShape) { return MiniMaxPreset{false, false}; };
  EXPECT_FALSE(model->deviceParams(host).traceRegionBytes.has_value());
  ::setenv("MINIMAX_H3_TRACE_DENOISE", "1", 1);
  EXPECT_TRUE(model->deviceParams(host).traceRegionBytes.has_value());
  EXPECT_EQ(
      make("tt-minimax-h3-ref2va", "galaxy")->deviceParams(host).l1SmallBytes,
      16384);
}

TEST(DiTMiniMax, Fl2vaAndRef2vaInputs) {
  const auto fl2va = make("tt-minimax-h3-fl2va", "galaxy");
  auto frames = [&](int pos) {
    return request(std::string(R"({"prompt":"x","image_prompts":[{"image":")") +
                   testImg + R"(","frame_pos":)" + std::to_string(pos) + "}]}");
  };
  expectRefused<RequestError>([&] { fl2va->validate(frames(3)); }, "0 or -1");
  // The pipeline serves fl2va as its t2va task and refuses an aspect_ratio
  // next to a keyframe.
  EXPECT_EQ(fl2va->adapterOptions({false})["task"].asString(), "t2va");
  expectRefused<RequestError>(
      [&] {
        fl2va->validate(request(
            std::string(
                R"({"prompt":"x","aspect_ratio":"1:1","image_prompts":[{"image":")") +
            testImg + R"(","frame_pos":0}]})"));
      },
      "must not be set with a keyframe");
  EXPECT_FALSE(fl2va->buildCall(frames(0)).isMember("aspect_ratio"));
  expectRefused<RequestError>(
      [&] {
        fl2va->validate(request(
            R"({"prompt":"x","image_prompts":[{"image":"not base64!","frame_pos":0}]})"));
      },
      "base64");
  fl2va->validate(frames(-1));
  const Json::Value call = fl2va->buildCall(frames(-1));
  EXPECT_EQ(call["last_image"].asString(), testImg);
  EXPECT_FALSE(call.isMember("first_image"));
  EXPECT_FALSE(
      fl2va->buildCall(request(R"({"prompt":"x"})")).isMember("last_image"));

  const auto ref = make("tt-minimax-h3-ref2va", "galaxy");
  expectRefused<RequestError>(
      [&] { ref->validate(request(R"({"prompt":"x"})")); }, "needs references");
  expectRefused<RequestError>(
      [&] {
        ref->validate(request(
            R"({"prompt":"x","references":{"videos":[{"url":"https://a"}]}})"));
      },
      "b64");
  expectRefused<RequestError>(
      [&] {
        ref->validate(request(
            std::string(R"({"prompt":"x","image_prompts":[{"image":")") +
            testImg + R"(","frame_pos":0}],"references":{"images":[{"b64":")" +
            testImg + R"("}]}})"));
      },
      "image_prompts");
  const DiTRequest ok =
      request(std::string(R"({"prompt":"x","references":{"images":[{"b64":")") +
              testImg + R"("}]}})");
  ref->validate(ok);
  const Json::Value refs = ref->buildCall(ok)["references"];
  EXPECT_EQ(refs["images"][0].asString(), testImg);
  EXPECT_TRUE(refs["audios"].empty());

  DiTRequest clips = ok;
  clips.references["videos"][0]["b64"] = "VklE";
  clips.references["videos"][0]["use_audio"] = false;
  clips.references["videos"][1]["b64"] = "VklE";
  ref->validate(clips);
  const auto flags = ref->buildCall(clips)["references"]["use_audio"];
  ASSERT_EQ(flags.size(), 2u);
  EXPECT_FALSE(flags[0].asBool());
  EXPECT_TRUE(flags[1].asBool());

  const Json::Value options = ref->adapterOptions({false});
  EXPECT_EQ(options["task"].asString(), "ref2va");
  EXPECT_TRUE(options["dit_fsdp"].asBool());
  EXPECT_TRUE(make("tt-minimax-h3-fl2va", "galaxy")
                  ->adapterOptions({false})["dit_fsdp"]
                  .asBool());
  EXPECT_FALSE(make("tt-minimax-h3-fl2va", "galaxy")
                   ->adapterOptions({true})["dit_fsdp"]
                   .asBool());
}

TEST(DiTMiniMax, ClientMistakesAreRequestErrorsNotJsonOrStdExceptions) {
  const auto t2va = make("tt-minimax-h3-fl2va", "galaxy");
  // A number too large for an int must not escape as std::out_of_range.
  expectRefused<RequestError>(
      [&] {
        t2va->buildCall(
            request(R"({"prompt":"x","aspect_ratio":"99999999999:1"})"));
      },
      "aspect_ratio");
  const auto ref = make("tt-minimax-h3-ref2va", "galaxy");
  auto refs = [&](const std::string& item) {
    return request(R"({"prompt":"x","references":{"images":[)" + item + "]}}");
  };
  // Not an object, b64 not a string, b64 not base64: all RequestErrors.
  expectRefused<RequestError>([&] { ref->validate(refs("5")); }, "object");
  expectRefused<RequestError>([&] { ref->validate(refs(R"({"b64":7})")); },
                              "base64");
  expectRefused<RequestError>(
      [&] { ref->validate(refs(R"({"b64":"not base64!"})")); }, "base64");
  expectRefused<RequestError>(
      [&] { ref->validate(refs(R"({"b64":"abcde"})")); }, "base64");
  expectRefused<RequestError>([&] { ref->validate(refs(R"({"b64":"ab=c"})")); },
                              "base64");
  ref->validate(refs(R"({"b64":"aGVs\nbG8="})"));  // line breaks are fine
  // What the adapter's decode_base64 accepts: a data: prefix, no padding.
  ref->validate(refs(R"({"b64":"data:image/png;base64,aGVsbG8="})"));
  ref->validate(refs(R"({"b64":"aGVsbG8"})"));
  expectRefused<RequestError>(
      [&] { ref->validate(refs(R"({"b64":"data:image/png"})")); }, "base64");
  // Audio alone, and too many images.
  expectRefused<RequestError>(
      [&] {
        ref->validate(request(
            R"({"prompt":"x","references":{"audios":[{"b64":"aGVsbG8="}]}})"));
      },
      "paired with at least one image or video");
  std::string tenImages;
  for (int i = 0; i < 10; ++i)
    tenImages += (i ? "," : "") + std::string(R"({"b64":"aGVsbG8="})");
  expectRefused<RequestError>([&] { ref->validate(refs(tenImages)); },
                              "at most 9 image");
  // An explicit canvas is checked at submit, not on the device.
  auto canvas = [&](const std::string& fields) {
    return request(R"({"prompt":"x",)" + fields + "}");
  };
  expectRefused<RequestError>(
      [&] { t2va->validate(canvas(R"("height":100)")); },
      "both height and width");
  expectRefused<RequestError>(
      [&] { t2va->validate(canvas(R"("height":0,"width":0)")); }, "positive");
  expectRefused<RequestError>(
      [&] { t2va->validate(canvas(R"("height":96,"width":5024)")); },
      "aspect ratio");
  expectRefused<RequestError>(
      [&] {
        ref->validate(canvas(
            R"("height":100,"width":64,"references":{"images":[{"b64":"aGVsbG8="}]})"));
      },
      "multiple of 32");
  t2va->validate(canvas(R"("height":704,"width":1280)"));
}

TEST(DiTMiniMax, LightX2VNeedsItsAdapterFile) {
  EnvGuard lora("MINIMAX_H3_LORA_PATH");
  const auto model = make("tt-minimax-h3-fl2va-lightx2v", "bh-galaxy");
  expectRefused<std::invalid_argument>([&] { model->adapterOptions({}); },
                                       "MINIMAX_H3_LORA_PATH");
  const fs::path file = fs::temp_directory_path() / "dit-lora.safetensors";
  std::ofstream(file) << "x";
  ::setenv("MINIMAX_H3_LORA_PATH", file.c_str(), 1);
  const Json::Value o = model->adapterOptions({});
  EXPECT_EQ(o["pipeline"].asString(), "turbo");
  EXPECT_EQ(o["video_shift"].asDouble(), 6.0);
  EXPECT_EQ(make("tt-minimax-h3-ref2va-lightx2v", "bh-galaxy")
                ->adapterOptions({})["video_shift"]
                .asDouble(),
            12.0);
  EXPECT_EQ(
      model->buildCall(request(R"({"prompt":"x"})"))["num_inference_steps"]
          .asInt(),
      5);
  fs::remove(file);
}

TEST(DiTMiniMax, HyperFlowNeedsItsAdapterFileAndSendsNoShift) {
  EnvGuard lora("MINIMAX_H3_LORA_PATH");
  const auto model = make("tt-minimax-h3-fl2va-hyperflow", "bh-galaxy");
  expectRefused<std::invalid_argument>([&] { model->adapterOptions({}); },
                                       "MINIMAX_H3_LORA_PATH");
  const fs::path file = fs::temp_directory_path() / "dit-hyperflow.safetensors";
  std::ofstream(file) << "x";
  ::setenv("MINIMAX_H3_LORA_PATH", file.c_str(), 1);
  for (const char* runner :
       {"tt-minimax-h3-fl2va-hyperflow", "tt-minimax-h3-ref2va-hyperflow"}) {
    const Json::Value o = make(runner, "bh-galaxy")->adapterOptions({});
    EXPECT_EQ(o["pipeline"].asString(), "hyperflow") << runner;
    EXPECT_EQ(o["lora_path"].asString(), file.string()) << runner;
    EXPECT_FALSE(o.isMember("video_shift")) << runner;
    EXPECT_FALSE(o.isMember("audio_shift")) << runner;
  }
  EXPECT_EQ(make("tt-minimax-h3-ref2va-hyperflow", "bh-galaxy")
                ->adapterOptions({})["task"]
                .asString(),
            "ref2va");
  EXPECT_EQ(
      model->buildCall(request(R"({"prompt":"x"})"))["num_inference_steps"]
          .asInt(),
      9);
  fs::remove(file);
}

TEST(DiTMiniMax, FastH3IsTextOnlyAndNeedsItsAdapterFile) {
  EnvGuard lora("MINIMAX_H3_LORA_PATH");
  const auto model = make("tt-minimax-h3-t2va-fasth3", "bh-galaxy");
  expectRefused<std::invalid_argument>([&] { model->adapterOptions({}); },
                                       "MINIMAX_H3_LORA_PATH");
  const fs::path file = fs::temp_directory_path() / "dit-fasth3.safetensors";
  std::ofstream(file) << "x";
  ::setenv("MINIMAX_H3_LORA_PATH", file.c_str(), 1);
  const Json::Value o = model->adapterOptions({});
  EXPECT_EQ(o["pipeline"].asString(), "fast");
  EXPECT_EQ(o["task"].asString(), "t2va");
  EXPECT_EQ(o["lora_path"].asString(), file.string());
  // The pipeline takes the checkpoint's shifts.
  EXPECT_FALSE(o.isMember("video_shift"));
  EXPECT_EQ(
      model->buildCall(request(R"({"prompt":"x"})"))["num_inference_steps"]
          .asInt(),
      5);
  expectRefused<RequestError>(
      [&] {
        model->validate(request(
            R"({"prompt":"x","image_prompts":[{"image":"aGVsbG8=","frame_pos":0}]})"));
      },
      "image_prompts");
  fs::remove(file);
}

TEST(DiTMiniMax, FastH3OmniNeedsItsExportDirectory) {
  EnvGuard exportDir("MINIMAX_H3_PDD_EXPORT");
  const auto model = make("tt-minimax-h3-ref2va-fasth3-omni", "bh-galaxy");
  expectRefused<std::invalid_argument>([&] { model->adapterOptions({}); },
                                       "MINIMAX_H3_PDD_EXPORT");
  const fs::path dir = fs::temp_directory_path() / "dit-fasth3-omni";
  fs::create_directories(dir);
  ::setenv("MINIMAX_H3_PDD_EXPORT", dir.c_str(), 1);
  const Json::Value o = model->adapterOptions({});
  EXPECT_EQ(o["pipeline"].asString(), "pdd");
  EXPECT_EQ(o["task"].asString(), "ref2va");
  EXPECT_EQ(o["pdd_export_dir"].asString(), dir.string());
  EXPECT_FALSE(o.isMember("lora_path"));
  EXPECT_EQ(
      model
          ->buildCall(request(
              R"({"prompt":"x","references":{"images":[{"b64":"aGVsbG8="}]}})"))
              ["num_inference_steps"]
          .asInt(),
      9);
  fs::remove(dir);
}
