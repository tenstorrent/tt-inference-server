// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include "runtime/dit/dit_model.hpp"

/**
 * The model classes. Values (mesh shapes, fabric, trace regions, guidance,
 * step counts, resolutions) mirror the Python server's
 * tt_model_runners/dit_runners.py and config/constants.py; a unit test
 * compares the runner list and mesh shapes with that config. Keep the rest in
 * sync by hand.
 */
namespace tt::dit {

// -- Wan2.2 -----------------------------------------------------------------

constexpr int kWan22NumFrames = 81;

// The I2V fine-tunes (dit_runners.py, config/constants.py WAN22_*).
constexpr int WAN22_ANISORA_NUM_STEPS = 8;
constexpr int WAN22_DISTILL_NUM_STEPS = 4;
constexpr int WAN22_LIGHTNING_NUM_STEPS = 4;
constexpr double WAN22_ANISORA_GUIDANCE_SCALE = 3.5;
/** Distilled weights bake guidance in: both experts run at 1.0. */
constexpr double WAN22_BAKED_GUIDANCE_SCALE = 1.0;
/** Fully optimized traces need more than the shared 125 MB region. */
constexpr long WAN22_ANISORA_BH_TRACE_REGION_BYTES = 200'000'000;
constexpr long WAN22_DISTILL_BH_TRACE_REGION_BYTES = 200'000'000;
constexpr double WAN22_LIGHTNING_BOUNDARY_RATIO = 0.875;

// The generations runner of Wan2.2 I2V A14B (generation_runners.py
// TTWan22I2VA14BRunner).
constexpr double WAN22_I2V_A14B_GUIDANCE_SCALE = 3.5;
constexpr double WAN22_I2V_A14B_FLOW_SHIFT = 5.0;
/** Per spatial bucket traced, each expert has one trace without DBCache and
 *  three with it. */
constexpr long WAN22_TRACE_REGION_BYTES_PER_BUCKET = 256L * 1024 * 1024;

/** (height, width): 720p on Galaxy-class meshes, 480p on smaller ones. */
std::pair<int, int> wan22Resolution(MeshShape mesh);

/** The (width, height) sizes Wan2.2 I2V and its fine-tunes serve on a mesh,
 *  the default first: tt-metal's served_resolutions
 *  (models/tt_dit/pipelines/wan/policy.py), with the quad held to 720p as the
 *  Python runner holds it (its SDPA chunk table has no 480p entry). */
std::vector<std::pair<int, int>> wan22I2VServedSizes(MeshShape mesh,
                                                     bool blackhole);

/** Whether a DEVICE value names a Blackhole system; for code that runs before
 *  a device is opened. */
bool isBlackholeDevice(const std::string& device);

/** Wan2.2 text-to-video. The base of the family: same resolution, fabric and
 *  call arguments; the fine-tunes override what differs. */
class WanModel : public DiTModel {
 public:
  WanModel(RunnerConfig config, ModelSpec spec);
  std::string adapterName() const override { return "wan_t2v"; }
  Json::Value adapterOptions(const HostEnv& host) const override;
  Json::Value buildCall(const DiTRequest& request) const override;
  DeviceParams deviceParams(const HostEnv& host) const override;

 protected:
  int height_;
  int width_;
  /** 0: the request decides. Distilled models run a fixed number of steps. */
  virtual int fixedSteps() const { return 0; }
  virtual double guidanceScale() const { return 4.0; }
  virtual double guidanceScale2() const { return 3.0; }
  /** Distilled models bake guidance in and take no negative prompt. */
  virtual bool usesNegativePrompt() const { return true; }
  /** Trace region on a Blackhole Galaxy-class mesh, if larger than the shared
   *  default. */
  virtual long largeBhTraceRegion() const { return 0; }
  int stepsFor(const DiTRequest& request) const override;
};

/** Image-conditioned Wan2.2: image_prompts go to the pipeline. One pipeline
 *  for every size the mesh serves (wan22I2VServedSizes), the size picked per
 *  request; the fine-tunes subclass the same tt-metal pipeline. */
class WanI2VModel : public WanModel {
 public:
  WanI2VModel(RunnerConfig config, ModelSpec spec)
      : WanModel(std::move(config), std::move(spec)) {}
  std::string adapterName() const override { return "wan_i2v"; }
  Json::Value adapterOptions(const HostEnv& host) const override;
  Json::Value buildCall(const DiTRequest& request) const override;
  DeviceParams deviceParams(const HostEnv& host) const override;
  std::vector<DiTRequest> warmupRequests(const HostEnv& host) const override;
  bool requiresImageConditioning() const override { return true; }

 protected:
  /** Trace region per spatial bucket, given the region one size needs. */
  virtual long traceRegionPerBucket(long oneSize) const { return oneSize; }
};

/** Wan2.2 I2V A14B behind the generations API: the guidance and shift of the
 *  Python generations runner. */
class WanI2VA14BModel : public WanI2VModel {
 public:
  using WanI2VModel::WanI2VModel;
  Json::Value buildCall(const DiTRequest& request) const override;

 protected:
  long traceRegionPerBucket(long) const override {
    return WAN22_TRACE_REGION_BYTES_PER_BUCKET;
  }
  double guidanceScale() const override {
    return WAN22_I2V_A14B_GUIDANCE_SCALE;
  }
  double guidanceScale2() const override {
    return WAN22_I2V_A14B_GUIDANCE_SCALE;
  }
};

// -- MiniMax-H3 -------------------------------------------------------------

constexpr int kMiniMaxSteps = 50;
constexpr int kMiniMaxLightX2VSteps = 5;
// The 9-point sigma grid (8 forwards) a HyperFlow adapter's header fixes.
constexpr int kMiniMaxHyperFlowSteps = 9;
constexpr int kMiniMaxFastH3Steps = 5;
constexpr int kMiniMaxFastH3OmniSteps = 9;

/** MiniMax-H3 text to video with sound (task t2va). Subclasses change the
 *  task, the step count, the pipeline class and the extra inputs. */
class MiniMaxModel : public DiTModel {
 public:
  MiniMaxModel(RunnerConfig config, ModelSpec spec);
  std::string adapterName() const override { return "minimax"; }
  Json::Value adapterOptions(const HostEnv& host) const override;
  Json::Value buildCall(const DiTRequest& request) const override;
  DeviceParams deviceParams(const HostEnv& host) const override;
  bool runsWarmupRequest() const override { return false; }
  /** The checks every task shares (an explicit canvas). */
  void validate(const DiTRequest& request) const override;

 protected:
  virtual std::string task() const { return "t2va"; }
  /** nullopt: FSDP on Wormhole, off on Blackhole. */
  virtual std::optional<bool> ditFsdp() const { return std::nullopt; }
  /** nullopt: 65536 on Blackhole, 32768 on Wormhole. */
  virtual std::optional<int> l1SmallBytes() const { return std::nullopt; }
  virtual int numInferenceSteps() const { return kMiniMaxSteps; }
  /** Adds the model-specific create() options. */
  virtual void addPipelineOptions(Json::Value&) const {}
  /** Adds the model-specific call arguments (keyframes, references). */
  virtual void addCallInputs(Json::Value&, const DiTRequest&) const {}
  int stepsFor(const DiTRequest&) const override { return numInferenceSteps(); }
};

/** Optional first (frame_pos 0) and last (frame_pos -1) keyframes; a text-only
 *  request runs as t2va. */
class MiniMaxFL2VAModel : public MiniMaxModel {
 public:
  using MiniMaxModel::MiniMaxModel;
  void validate(const DiTRequest& request) const override;

 protected:
  // task() stays "t2va": that pipeline task also serves fl2va, and the
  // pipeline refuses "fl2va".
  void addCallInputs(Json::Value& call, const DiTRequest& r) const override;
};

/** references.images / .videos / .audios (base64). Loads transformer_ref/,
 *  which needs FSDP to fit. */
class MiniMaxRef2VAModel : public MiniMaxModel {
 public:
  using MiniMaxModel::MiniMaxModel;
  void validate(const DiTRequest& request) const override;

 protected:
  std::string task() const override { return "ref2va"; }
  std::optional<bool> ditFsdp() const override { return true; }
  // The video VAE's taps=3 encoder clashes with a 65536 pool.
  std::optional<int> l1SmallBytes() const override { return 16384; }
  void addCallInputs(Json::Value& call, const DiTRequest& r) const override;
};

/** Binds a lightx2v 4-step Turbo adapter (MINIMAX_H3_LORA_PATH). Each adapter
 *  was distilled at its own (video, audio) shift; a wrong shift still runs,
 *  over the wrong sigma grid, so it is pinned per model. */
template <class Base>
class LightX2VModel : public Base {
 public:
  LightX2VModel(RunnerConfig config, ModelSpec spec, double videoShift,
                double audioShift)
      : Base(std::move(config), std::move(spec)),
        videoShift_(videoShift),
        audioShift_(audioShift) {}

 protected:
  int numInferenceSteps() const override { return kMiniMaxLightX2VSteps; }
  void addPipelineOptions(Json::Value& options) const override;

 private:
  double videoShift_;
  double audioShift_;
};

/** The shared part of LightX2VModel::addPipelineOptions. */
void addLightX2VOptions(Json::Value& options, const std::string& modelName,
                        double videoShift, double audioShift);

template <class Base>
void LightX2VModel<Base>::addPipelineOptions(Json::Value& options) const {
  options["pipeline"] = "turbo";
  addLightX2VOptions(options, this->spec().logName, videoShift_, audioShift_);
}

/** FastVideo's FastH3 4-step student (MINIMAX_H3_LORA_PATH), distilled for
 *  text to video with sound only: the pipeline refuses a keyframe. */
class MiniMaxFastH3Model : public MiniMaxModel {
 public:
  using MiniMaxModel::MiniMaxModel;
  void validate(const DiTRequest& request) const override;

 protected:
  // The pipeline refuses any other count: its sigma ladder has 5 points.
  int numInferenceSteps() const override { return kMiniMaxFastH3Steps; }
  void addPipelineOptions(Json::Value& options) const override;
};

/** Ref2VA on FastVideo's FastH3 OmniRef PDD export (MINIMAX_H3_PDD_EXPORT),
 *  which replaces transformer_ref/ and fixes the shifts and the forwards. */
class MiniMaxFastH3OmniModel : public MiniMaxRef2VAModel {
 public:
  using MiniMaxRef2VAModel::MiniMaxRef2VAModel;

 protected:
  // The export's 8 forwards plus one; the pipeline refuses any other count.
  int numInferenceSteps() const override { return kMiniMaxFastH3OmniSteps; }
  void addPipelineOptions(Json::Value& options) const override;
};

/** AniSora V3.2: 8 steps, real classifier-free guidance of 3.5 on both experts.
 */
class WanAniSoraModel : public WanI2VModel {
 public:
  using WanI2VModel::WanI2VModel;
  std::string adapterName() const override { return "wan_anisora"; }
  std::vector<std::pair<std::string, std::string>> envDefaults() const override;

 protected:
  int fixedSteps() const override { return WAN22_ANISORA_NUM_STEPS; }
  double guidanceScale() const override { return WAN22_ANISORA_GUIDANCE_SCALE; }
  double guidanceScale2() const override {
    return WAN22_ANISORA_GUIDANCE_SCALE;
  }
  long largeBhTraceRegion() const override {
    return WAN22_ANISORA_BH_TRACE_REGION_BYTES;
  }
};

/** LightX2V 4-step distilled weights: guidance is baked in. */
class WanDistillModel : public WanI2VModel {
 public:
  using WanI2VModel::WanI2VModel;
  std::string adapterName() const override { return "wan_distill"; }
  std::vector<std::pair<std::string, std::string>> envDefaults() const override;

 protected:
  int fixedSteps() const override { return WAN22_DISTILL_NUM_STEPS; }
  double guidanceScale() const override { return WAN22_BAKED_GUIDANCE_SCALE; }
  double guidanceScale2() const override { return WAN22_BAKED_GUIDANCE_SCALE; }
  bool usesNegativePrompt() const override { return false; }
  long largeBhTraceRegion() const override {
    return WAN22_DISTILL_BH_TRACE_REGION_BYTES;
  }
};

/** LoRA adapters from LORA_HIGH_PATH / LORA_LOW_PATH fused into both experts.
 */
class WanLoraModel : public WanI2VModel {
 public:
  using WanI2VModel::WanI2VModel;
  std::string adapterName() const override { return "wan_lora"; }
  Json::Value adapterOptions(const HostEnv& host) const override;
};

/** lightx2v Wan2.2-Lightning 4-step LoRA; downloaded unless LORA_*_PATH is set.
 */
class WanLightningModel : public WanLoraModel {
 public:
  using WanLoraModel::WanLoraModel;
  Json::Value adapterOptions(const HostEnv& host) const override;

 protected:
  int fixedSteps() const override { return WAN22_LIGHTNING_NUM_STEPS; }
  double guidanceScale() const override { return WAN22_BAKED_GUIDANCE_SCALE; }
  double guidanceScale2() const override { return WAN22_BAKED_GUIDANCE_SCALE; }
  bool usesNegativePrompt() const override { return false; }
};

// -- Mochi ------------------------------------------------------------------

/** Mochi-1: 168 frames at 480x848, the pipeline's own defaults. */
class MochiModel : public DiTModel {
 public:
  using DiTModel::DiTModel;
  std::string adapterName() const override { return "mochi"; }
  Json::Value adapterOptions(const HostEnv& host) const override;
  Json::Value buildCall(const DiTRequest& request) const override;
};

/** Binds a HyperFlow 8-step adapter (MINIMAX_H3_LORA_PATH). The adapter's
 *  header fixes the sigma grid and the pipeline runs it at the checkpoint's
 *  shifts, so no shift is sent. */
template <class Base>
class HyperFlowModel : public Base {
 public:
  HyperFlowModel(RunnerConfig config, ModelSpec spec)
      : Base(std::move(config), std::move(spec)) {}

 protected:
  int numInferenceSteps() const override { return kMiniMaxHyperFlowSteps; }
  void addPipelineOptions(Json::Value& options) const override;
};

/** The shared part of HyperFlowModel::addPipelineOptions. */
void addHyperFlowOptions(Json::Value& options, const std::string& modelName);

template <class Base>
void HyperFlowModel<Base>::addPipelineOptions(Json::Value& options) const {
  options["pipeline"] = "hyperflow";
  addHyperFlowOptions(options, this->spec().logName);
}

// -- LTX-2.3 ----------------------------------------------------------------

/** The one shape the pipeline's traces are captured for. */
constexpr int LTX_NUM_FRAMES = 153;
constexpr int LTX_HEIGHT = 1088;
constexpr int LTX_WIDTH = 1920;
constexpr double LTX_FPS = 25.0;

/** Nearest legal LTX frame count, (n - 1) % 8 == 0. */
int ltxSnapNumFrames(long n);

/** LTX-2.3 distilled text to audio-video. The pipeline writes the mp4 (h264 +
 *  aac) itself, so the call names the output file and the adapter returns its
 *  path. A request may only ask for the served shape. */
class LtxModel : public DiTModel {
 public:
  LtxModel(RunnerConfig config, ModelSpec spec)
      : DiTModel(std::move(config), std::move(spec)) {}
  std::string adapterName() const override { return "ltx"; }
  Json::Value adapterOptions(const HostEnv& host) const override;
  Json::Value buildCall(const DiTRequest& request) const override;
  DeviceParams deviceParams(const HostEnv& host) const override;
  void validate(const DiTRequest& request) const override;
};

}  // namespace tt::dit
