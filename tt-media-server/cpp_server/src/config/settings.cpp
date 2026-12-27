// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "config/settings.hpp"

#include <json/json.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "config/defaults.hpp"
#include "config/runner_config.hpp"
#include "config/types.hpp"
#include "utils/logger.hpp"
#include "utils/tokenizers/tokenizer.hpp"

namespace tt::config {

namespace {

/** Convert string to lowercase for case-insensitive environment variable
 * parsing. */
std::string toLower(std::string s) {
  std::transform(s.begin(), s.end(), s.begin(),
                 [](unsigned char c) { return std::tolower(c); });
  return s;
}

std::string envString(const char* name, const std::string& defaultValue) {
  const char* v = std::getenv(name);
  return v ? std::string(v) : defaultValue;
}

std::string resolveBlazeSocketDescriptorPrefix() {
  switch (modelType()) {
    case ModelType::DEEPSEEK_R1_0528:
      return "deepseek";
    case ModelType::LLAMA_3_1_8B_INSTRUCT:
      return "llama";
    case ModelType::KIMI_K2_6:
    case ModelType::KIMI_K2_7_CODE:
      return "kimi";
    case ModelType::GPT_OSS_120B:
      return "gpt-oss";
    case ModelType::MINIMAX_M2_7:
      return "minimax-m2";
    case ModelType::MINIMAX_M3:
      return "minimax-m3";
    case ModelType::GLM_5_1:
    case ModelType::GLM_5_2:
      return "glm";
    case ModelType::DEEPSEEK_V4_PRO:
      return "deepseek";
  }
  throw std::runtime_error("Unsupported model type for Blaze socket prefix");
}

uint32_t resolveBlazeNumberOfPipelineStages() {
  switch (modelType()) {
    case ModelType::DEEPSEEK_R1_0528:
      return 64;
    case ModelType::LLAMA_3_1_8B_INSTRUCT:
      return 40;
    case ModelType::KIMI_K2_6:
    case ModelType::KIMI_K2_7_CODE:
      return 64;
    case ModelType::GPT_OSS_120B:
      return 64;
    case ModelType::MINIMAX_M2_7:
    case ModelType::MINIMAX_M3:
      return 64;
    case ModelType::GLM_5_1:
    case ModelType::GLM_5_2:
      return 80;
    default:
      return defaults::BLAZE_NUMBER_OF_PIPELINE_STAGES;
  }
}

/** Read env string and convert to lowercase for case-insensitive parsing. */
std::string envStringLower(const char* name, const std::string& defaultValue) {
  return toLower(envString(name, defaultValue));
}

unsigned long envUlong(const char* name, unsigned long defaultValue) {
  const char* v = std::getenv(name);
  if (!v || !*v) return defaultValue;
  try {
    return std::stoul(v);
  } catch (const std::exception&) {
    return defaultValue;
  }
}

float envFloat(const char* name, float defaultValue) {
  const char* v = std::getenv(name);
  if (!v || !*v) return defaultValue;
  try {
    size_t consumed = 0;
    const float parsed = std::stof(v, &consumed);
    // Reject trailing junk ("0.6x") rather than silently taking the prefix:
    // a sampling value that is quietly not what was asked for is worse than
    // one that is loudly rejected.
    if (consumed != std::string(v).size()) {
      TT_LOG_WARN("[Config] {}=\"{}\" is not a number, using default={}", name,
                  v, defaultValue);
      return defaultValue;
    }
    return parsed;
  } catch (const std::exception&) {
    TT_LOG_WARN("[Config] {}=\"{}\" is not a number, using default={}", name, v,
                defaultValue);
    return defaultValue;
  }
}

bool envBool(const char* name, bool defaultValue) {
  const char* v = std::getenv(name);
  if (!v || !*v) return defaultValue;
  const std::string lower = toLower(v);
  if (lower == "1" || lower == "true" || lower == "yes" || lower == "on") {
    return true;
  }
  if (lower == "0" || lower == "false" || lower == "no" || lower == "off") {
    return false;
  }
  return defaultValue;
}

/** Read a KV cache block size env var; value must be divisible by 32. */
size_t kvCacheSizeFromEnv(const char* envName, size_t defaultValue) {
  size_t value = static_cast<size_t>(envUlong(envName, defaultValue));
  if (value % 32) {
    TT_LOG_WARN("[Config] {}={} is not divisible by 32, using default={}",
                envName, value, defaultValue);
    return defaultValue;
  }
  return value;
}

/** Parse DEVICE_IDS like Python: "(0,1,2,3),(4,5,6,7)" -> ["0,1,2,3",
 * "4,5,6,7"]. */
std::vector<std::string> parseDeviceIds(const std::string& raw) {
  std::string s;
  for (char c : raw) {
    if (c != ' ') s += c;
  }
  if (s.empty()) {
    return {""};  // DEVICE_IDS="" means one worker, visible devices empty (use
                  // all).
  }
  std::vector<std::string> out;
  const std::string sep = "),(";
  size_t pos = 0;
  for (;;) {
    size_t next = s.find(sep, pos);
    std::string segment =
        (next == std::string::npos) ? s.substr(pos) : s.substr(pos, next - pos);
    if (!segment.empty()) {
      if (segment.front() == '(') segment.erase(0, 1);
      if (segment.back() == ')') segment.pop_back();
    }
    out.push_back(std::move(segment));
    if (next == std::string::npos) break;
    pos = next + sep.size();
  }
  return out;
}

const std::vector<std::string>& deviceIdsParsed() {
  static const std::vector<std::string> cached =
      parseDeviceIds(envString("DEVICE_IDS", defaults::DEVICE_IDS));
  return cached;
}

}  // namespace

ModelService modelService() {
  static const ModelService cached = modelServiceFromString(
      envStringLower("MODEL_SERVICE", defaults::MODEL_SERVICE));
  return cached;
}

bool isEmbeddingService() { return modelService() == ModelService::EMBEDDING; }

bool isLlmService() { return modelService() == ModelService::LLM; }

bool isImageService() { return modelService() == ModelService::IMAGE; }

bool isTtsService() { return modelService() == ModelService::TTS; }

std::string runnerType() { return toString(modelService()); }

size_t numWorkers() { return deviceIdsParsed().size(); }

size_t callbackPoolThreads() {
  static const size_t cached = [] {
    // CALLBACK_POOL_THREADS=N picks an explicit size; 0 or unset auto-scales.
    const size_t fromEnv =
        static_cast<size_t>(envUlong("CALLBACK_POOL_THREADS", 0));
    if (fromEnv > 0) {
      return std::min(fromEnv, defaults::CALLBACK_POOL_THREADS_MAX);
    }
    // Auto: at least the legacy floor, never less than the per-deploy worker
    // count so HTTP dispatch threads never silently cap below DEVICE_IDS
    // (the root cause of 16-wide serialization on 32-chip Galaxy SDXL).
    return std::min(
        std::max<size_t>(numWorkers(), defaults::CALLBACK_POOL_THREADS_MIN),
        defaults::CALLBACK_POOL_THREADS_MAX);
  }();
  return cached;
}

unsigned batchTimeoutMs() {
  return static_cast<unsigned>(
      envUlong("MAX_BATCH_DELAY_TIME_MS", defaults::MAX_BATCH_DELAY_TIME_MS));
}

std::string pythonPath() {
  return envString("TT_PYTHON_PATH", defaults::TT_PYTHON_PATH);
}

static std::filesystem::path tokenizersDir() {
  std::error_code ec;
  std::filesystem::path exePath =
      std::filesystem::read_symlink("/proc/self/exe", ec);
  if (!ec) {
    std::filesystem::path dir =
        exePath.parent_path().parent_path() / "tokenizers";
    if (std::filesystem::is_directory(dir)) {
      return dir;
    }
  }
  return {};
}

std::string tokenizerPath(ModelType model) {
  auto base = tokenizersDir();
  if (base.empty()) return "";
  std::string modelDir = utils::tokenizers::tokenizerDirForModel(model);
  std::filesystem::path jsonPath = base / modelDir / "tokenizer.json";
  if (std::filesystem::exists(jsonPath)) {
    return std::filesystem::absolute(jsonPath).string();
  }
  std::filesystem::path tiktokenPath = base / modelDir / "tiktoken.model";
  if (std::filesystem::exists(tiktokenPath)) {
    return std::filesystem::absolute(tiktokenPath).string();
  }
  return "";
}

std::string tokenizerPath() { return tokenizerPath(modelType()); }

std::string tokenizerConfigPath(ModelType model) {
  auto base = tokenizersDir();
  if (base.empty()) return "";
  std::string modelDir = utils::tokenizers::tokenizerDirForModel(model);
  std::filesystem::path p = base / modelDir / "tokenizer_config.json";
  if (std::filesystem::exists(p)) {
    return std::filesystem::absolute(p).string();
  }
  return "";
}

std::string tokenizerConfigPath() { return tokenizerConfigPath(modelType()); }

std::string modelConfigPath(ModelType model) {
  auto base = tokenizersDir();
  if (base.empty()) return "";
  std::string modelDir = utils::tokenizers::tokenizerDirForModel(model);
  std::filesystem::path p = base / modelDir / "config.json";
  if (std::filesystem::exists(p)) {
    return std::filesystem::absolute(p).string();
  }
  return "";
}

std::string modelConfigPath() { return modelConfigPath(modelType()); }

std::string visibleDevicesForWorker(size_t workerIndex) {
  const auto& ids = deviceIdsParsed();
  if (workerIndex < ids.size()) return ids[workerIndex];
  return "";
}

std::string blazeSocketDescriptorPrefix() {
  static const std::string cached = envString(
      "BLAZE_SOCKET_DESCRIPTOR_PREFIX", resolveBlazeSocketDescriptorPrefix());
  return cached;
}

unsigned pmConnectTimeoutMs() {
  return static_cast<unsigned>(
      envUlong("PM_CONNECT_TIMEOUT_MS", defaults::PM_CONNECT_TIMEOUT_MS));
}

size_t pmMaxUsers() {
  return static_cast<size_t>(envUlong("PM_MAX_USERS", defaults::PM_MAX_USERS));
}

unsigned warmupTimeoutMs() {
  return static_cast<unsigned>(
      envUlong("WARMUP_TIMEOUT_MS", defaults::WARMUP_TIMEOUT_MS));
}

unsigned outputHangTimeoutMs() {
  return static_cast<unsigned>(
      envUlong("OUTPUT_HANG_TIMEOUT_MS", defaults::OUTPUT_HANG_TIMEOUT_MS));
}

std::string ttTaskQueueName() {
  return envString("TT_TASK_QUEUE", defaults::TT_TASK_QUEUE);
}

std::string wireFormat() {
  return envString("WIRE_FORMAT", defaults::WIRE_FORMAT);
}

std::string ttResultQueueName() {
  return envString("TT_RESULT_QUEUE", defaults::TT_RESULT_QUEUE);
}

std::string ttCancelQueueName() {
  return envString("TT_CANCEL_QUEUE", defaults::TT_CANCEL_QUEUE);
}

std::string ttMediaTaskQueueName() {
  return envString("TT_MEDIA_TASK_QUEUE", defaults::TT_MEDIA_TASK_QUEUE);
}

std::string ttMediaResultQueueName() {
  return envString("TT_MEDIA_RESULT_QUEUE", defaults::TT_MEDIA_RESULT_QUEUE);
}

std::string ttWarmupSignalsQueueName() {
  return envString("TT_WARMUP_SIGNALS_QUEUE",
                   defaults::TT_WARMUP_SIGNALS_QUEUE);
}

uint32_t modelNumLayers() {
  return envUlong("MODEL_NUM_LAYERS", defaults::MODEL_NUM_LAYERS);
}

uint32_t prefillChunkSize() {
  return envUlong("PREFILL_CHUNK_SIZE", defaults::PREFILL_CHUNK_SIZE);
}

std::string ttMemoryRequestQueueName() {
  return envString("TT_MEMORY_REQUEST_QUEUE",
                   defaults::TT_MEMORY_REQUEST_QUEUE);
}

std::string ttMemoryResultQueueName() {
  return envString("TT_MEMORY_RESULT_QUEUE", defaults::TT_MEMORY_RESULT_QUEUE);
}

std::string workerMetricsShmName() {
  return envString("TT_WORKER_METRICS_SHM", defaults::TT_WORKER_METRICS_SHM);
}

size_t resultQueueCapacity() {
  return envUlong("RESULT_QUEUE_CAPACITY", defaults::RESULT_QUEUE_CAPACITY);
}

size_t cancelQueueCapacity() {
  return envUlong("CANCEL_QUEUE_CAPACITY", defaults::CANCEL_QUEUE_CAPACITY);
}

size_t memoryQueueCapacity() {
  return envUlong("MEMORY_QUEUE_CAPACITY", defaults::MEMORY_QUEUE_CAPACITY);
}

unsigned mockPrefillLatencyMs() {
  return static_cast<unsigned>(
      envUlong("MOCK_PREFILL_CHUNK_LATENCY_MS",
               defaults::MOCK_PREFILL_CHUNK_LATENCY_MS));
}

unsigned mockStageLatencyUs() {
  return static_cast<unsigned>(
      envUlong("MOCK_STAGE_LATENCY_US", defaults::MOCK_STAGE_LATENCY_US));
}

uint32_t mockPipelineStages() {
  return static_cast<uint32_t>(
      envUlong("MOCK_PIPELINE_STAGES", defaults::MOCK_PIPELINE_STAGES));
}

uint32_t mockPrefillChunkSize() {
  return static_cast<uint32_t>(
      envUlong("MOCK_PREFILL_RR_TOKENS", defaults::MOCK_PREFILL_CHUNK_SIZE));
}

uint32_t mockDecodeTokenId() {
  return static_cast<uint32_t>(
      envUlong("MOCK_DECODE_TOKEN_ID", defaults::MOCK_DECODE_TOKEN_ID));
}

BlazeConfig blazeConfig() {
  static const BlazeConfig cached = [] {
    BlazeConfig cfg;
    std::string backend =
        envStringLower("LLM_DEVICE_BACKEND", defaults::LLM_DEVICE_BACKEND);
    if (backend == "pipeline_manager") {
      cfg.runner_type = ModelRunnerType::PIPELINE_MANAGER;
    } else if (backend == "mock_scheduler") {
      cfg.runner_type = ModelRunnerType::MOCK_SCHEDULER;
    } else {
      // Default and "mock_pipeline" both route through the blaze mock pipeline.
      cfg.runner_type = ModelRunnerType::MOCK_PIPELINE;
    }

    // Sizing & timeouts
    cfg.maxUsers = pmMaxUsers();
    cfg.warmupTimeoutMs = warmupTimeoutMs();
    cfg.outputHangTimeoutMs = outputHangTimeoutMs();

    // Scheduler params
    cfg.modelNumLayers = modelNumLayers();
    cfg.prefillChunkSize = prefillChunkSize();
    cfg.enableMigration = enableMigration();
    cfg.prefillUseRemoteKvManager = prefillUseRemoteKvManager();
    cfg.migrationPrefillEndpointId = migrationPrefillEndpointId();
    cfg.migrationDecodeEndpointId = migrationDecodeEndpointId();
    cfg.specDecodeMode = specDecodeMode();
    cfg.specLevel = specLevel();
    cfg.blazeNumberOfPipelineStages = blazeNumberOfPipelineStages();

    // Pipeline / channel config
    cfg.blazeSocketDescriptorPrefix = blazeSocketDescriptorPrefix();
    cfg.pmConnectTimeoutMs = pmConnectTimeoutMs();
    cfg.wireFormat = wireFormat();
    cfg.prefillAckChannelName = prefillAckChannelName();
    cfg.migrationCmdQueueName = migrationCmdQueueName();
    cfg.migrationTableQueueName = migrationTableQueueName();
    cfg.migrationRespQueueName = migrationRespQueueName();

    // Mock pipeline knobs
    cfg.numPipelineStages = mockPipelineStages();
    cfg.mockStageLatencyUs = mockStageLatencyUs();
    cfg.mockPrefillLatencyMs = mockPrefillLatencyMs();
    cfg.mockDecodeTokenId = mockDecodeTokenId();

    // Generation fallbacks read by blaze_utils
    cfg.maxContextLength = maxContextLength();
    return cfg;
  }();
  return cached;
}

namespace {

/** Parse "WxH" (case-insensitive 'x'); std::nullopt if malformed or either
 *  dimension is non-positive. Strict: rejects trailing junk like
 * "1024x1024foo". */
std::optional<std::pair<size_t, size_t>> parseResolution(const std::string& s) {
  std::istringstream ss(s);
  long long w = 0, h = 0;
  char sep = 0;
  ss >> w >> sep >> h;
  if (!ss || w <= 0 || h <= 0 || (sep != 'x' && sep != 'X')) {
    return std::nullopt;
  }
  ss >> std::ws;
  if (!ss.eof()) {
    return std::nullopt;
  }
  return std::make_pair(static_cast<size_t>(w), static_cast<size_t>(h));
}

/** Parse "1,1" / "2,4" -> {1,1} / {2,4}. Empty/whitespace -> {1,1}. Rejects
 *  single-axis input ("8") with a clear error: silently promoting to {8, 1}
 *  would flip tensor parallelism on without the operator asking for it.
 *  Rejects more than 2 dims and trailing junk: the rest of the code indexes
 *  [0]/[1] and treats the mesh as (rows, cols). */
std::vector<size_t> parseMeshShape(const std::string& s) {
  std::vector<size_t> out;
  std::istringstream ss(s);
  size_t v = 0;
  while (ss >> v) {
    out.push_back(v);
    if (ss.peek() == ',') ss.ignore();
  }
  ss >> std::ws;
  if (!ss.eof()) {
    throw std::runtime_error(
        "[Config] DEVICE_MESH_SHAPE has trailing junk after parsing; "
        "expected 'rows,cols', got '" +
        s + "'");
  }
  if (out.empty()) return {1, 1};
  if (out.size() == 1) {
    throw std::runtime_error(
        "[Config] DEVICE_MESH_SHAPE must be 'rows,cols' (e.g. '1,1' for "
        "single device, '2,4' for 2x4 mesh); got '" +
        s + "'");
  }
  if (out.size() > 2) {
    throw std::runtime_error(
        "[Config] DEVICE_MESH_SHAPE must be 2-D 'rows,cols'; got '" + s +
        "' with " + std::to_string(out.size()) + " dimensions");
  }
  if (out[0] == 0 || out[1] == 0) {
    throw std::runtime_error(
        "[Config] DEVICE_MESH_SHAPE dimensions must be >= 1; got '" + s + "'");
  }
  return out;
}

/** Shared reader for every in-process media runner config. */
void readMediaRunnerConfig(MediaRunnerConfigBase& cfg) {
  cfg.max_batch_size = static_cast<size_t>(envUlong("MAX_BATCH_SIZE", 1));
  cfg.device_mesh_shape = parseMeshShape(envString("DEVICE_MESH_SHAPE", "1,1"));
  cfg.is_galaxy = envBool("IS_GALAXY", false);
  cfg.device = envStringLower("DEVICE", "");
  cfg.model_weights_path = envString("MODEL_WEIGHTS_PATH", "");
  cfg.weights_distribution_timeout_seconds = static_cast<unsigned>(
      envUlong("WEIGHTS_DISTRIBUTION_TIMEOUT_SECONDS", 1800));
  cfg.visible_devices = visibleDevicesForWorker(0);
}

}  // namespace

ImageConfig imageEngineConfig() {
  static const ImageConfig cached = [] {
    ImageConfig cfg;
    const std::string runner =
        envStringLower("MODEL_RUNNER_TYPE", "tt_sdxl_generate");
    if (runner == "tt_sdxl_generate") {
      cfg.runner_type = ModelRunnerType::TT_SDXL_GENERATE;
    } else if (runner == "tt_sdxl_image_to_image") {
      cfg.runner_type = ModelRunnerType::TT_SDXL_IMAGE_TO_IMAGE;
    } else if (runner == "tt_sdxl_edit") {
      cfg.runner_type = ModelRunnerType::TT_SDXL_EDIT;
    } else {
      throw std::runtime_error(
          "[Config] Unknown image MODEL_RUNNER_TYPE='" + runner +
          "'; expected one of: tt_sdxl_generate, tt_sdxl_image_to_image, "
          "tt_sdxl_edit");
    }

    readMediaRunnerConfig(cfg);

    if (auto wh = parseResolution(envString("SDXL_IMAGE_RESOLUTION", ""))) {
      cfg.imageWidth = wh->first;
      cfg.imageHeight = wh->second;
    }
    return cfg;
  }();
  return cached;
}

TtsConfig ttsEngineConfig() {
  static const TtsConfig cached = [] {
    TtsConfig cfg;
    const std::string runner = envStringLower("MODEL_RUNNER_TYPE", "tt_tts");
    if (runner == "tt_tts") {
      cfg.runner_type = ModelRunnerType::TT_TTS;
    } else if (runner == "mock_tts") {
      cfg.runner_type = ModelRunnerType::MOCK_SCHEDULER;
    } else {
      throw std::runtime_error("[Config] Unknown TTS MODEL_RUNNER_TYPE='" +
                               runner + "'; expected one of: tt_tts, mock_tts");
    }

    cfg.maxBatchSize = static_cast<size_t>(
        envUlong("TTS_MAX_BATCH_SIZE", defaults::TTS_MAX_BATCH_SIZE));
    if (cfg.maxBatchSize == 0) {
      throw std::runtime_error("[Config] TTS_MAX_BATCH_SIZE must be >= 1");
    }
    // Page width (m) is capped by the wire; batch size (B) is not. Rejecting
    // an out-of-range m here rather than letting TtsScheduler throw keeps the
    // failure at config-parse time with the env var name in the message.
    cfg.pageWidth = static_cast<size_t>(
        envUlong("TTS_PAGE_WIDTH", defaults::TTS_PAGE_WIDTH));
    if (cfg.pageWidth > defaults::TTS_PAGE_WIDTH_MAX) {
      throw std::runtime_error("[Config] TTS_PAGE_WIDTH must be in [1, " +
                               std::to_string(defaults::TTS_PAGE_WIDTH_MAX) +
                               "], or 0 to follow TTS_MAX_BATCH_SIZE");
    }
    // Admission: the service takes a request while fewer than
    // min(TTS_TASK_QUEUE_CAPACITY, TTS_MAX_USERS) are in flight, and answers
    // 429 otherwise. TTS_MAX_USERS is the scheduler's slot count and must stay
    // at or below the SpeechLM's --n-slots. With voice prompt reuse
    // (TTS_PREFIX_REUSE=2) set TTS_TASK_QUEUE_CAPACITY to the concurrency you
    // serve and TTS_MAX_USERS above it (about 1.5x): the spare slots keep voices
    // warm for the next request. Without reuse, extra slots do nothing.
    cfg.maxUsers =
        static_cast<size_t>(envUlong("TTS_MAX_USERS", defaults::PM_MAX_USERS));
    cfg.connectTimeoutMs = static_cast<unsigned>(
        envUlong("TTS_CONNECT_TIMEOUT_MS", defaults::PM_CONNECT_TIMEOUT_MS));
    cfg.outputHangTimeoutMs = static_cast<unsigned>(envUlong(
        "TTS_OUTPUT_HANG_TIMEOUT_MS", defaults::OUTPUT_HANG_TIMEOUT_MS));

    cfg.taskQueueCapacity = static_cast<size_t>(
        envUlong("TTS_TASK_QUEUE_CAPACITY", defaults::MAX_QUEUE_SIZE));
    cfg.audioQueueCapacity = static_cast<size_t>(envUlong(
        "TTS_AUDIO_QUEUE_CAPACITY", defaults::TTS_AUDIO_QUEUE_CAPACITY));
    cfg.cancelQueueCapacity = static_cast<size_t>(
        envUlong("TTS_CANCEL_QUEUE_CAPACITY", defaults::CANCEL_QUEUE_CAPACITY));
    cfg.preprocessTokenizers = static_cast<size_t>(envUlong(
        "TTS_PREPROCESS_TOKENIZERS", defaults::TTS_PREPROCESS_TOKENIZERS));
    if (cfg.preprocessTokenizers == 0) {
      throw std::runtime_error("[Config] TTS_PREPROCESS_TOKENIZERS must be >= 1");
    }

    // Chunk ramp: first / second / steady. The ceiling is TTS_CHUNK_TOKENS_MAX
    // (the 1 s audio-quality cap), NOT TTS_CHUNK_TOKENS -- bounding by the
    // default would make the steady size lowerable but never raisable.
    auto readChunk = [&](const char* name, uint32_t dflt) {
      auto v = static_cast<uint32_t>(envUlong(name, dflt));
      if (v == 0 || v > defaults::TTS_CHUNK_TOKENS_MAX) {
        throw std::runtime_error(
            std::string("[Config] ") + name + " must be in [1, " +
            std::to_string(defaults::TTS_CHUNK_TOKENS_MAX) + "]");
      }
      return v;
    };
    // Speech sampling. Ranges mirror the device-side clamps so a bad value is
    // rejected here, by name, instead of being silently clamped on device.
    cfg.temperature = envFloat("TTS_TEMPERATURE", defaults::TTS_TEMPERATURE);
    if (!(cfg.temperature > 0.0F)) {
      throw std::runtime_error("[Config] TTS_TEMPERATURE must be > 0");
    }
    cfg.topP = envFloat("TTS_TOP_P", defaults::TTS_TOP_P);
    if (cfg.topP <= 0.0F || cfg.topP > 1.0F) {
      throw std::runtime_error("[Config] TTS_TOP_P must be in (0, 1]");
    }
    cfg.topK = static_cast<uint32_t>(envUlong("TTS_TOP_K", defaults::TTS_TOP_K));
    if (cfg.topK < 1 || cfg.topK > defaults::TTS_TOP_K_MAX) {
      throw std::runtime_error(
          "[Config] TTS_TOP_K must be in [1, " +
          std::to_string(defaults::TTS_TOP_K_MAX) + "]");
    }
    cfg.repetitionPenalty =
        envFloat("TTS_REPETITION_PENALTY", defaults::TTS_REPETITION_PENALTY);
    // Divisive, so 0 or a negative value would blow up or flip the logits.
    if (!(cfg.repetitionPenalty > 0.0F) || std::isinf(cfg.repetitionPenalty)) {
      throw std::runtime_error("[Config] TTS_REPETITION_PENALTY must be > 0 (1 = off)");
    }
    cfg.frequencyPenalty =
        envFloat("TTS_FREQUENCY_PENALTY", defaults::TTS_FREQUENCY_PENALTY);
    if (!std::isfinite(cfg.frequencyPenalty)) {
      throw std::runtime_error("[Config] TTS_FREQUENCY_PENALTY must be a finite number (0 = off)");
    }

    cfg.firstChunkTokens =
        readChunk("TTS_FIRST_CHUNK_TOKENS", defaults::TTS_FIRST_CHUNK_TOKENS);
    cfg.secondChunkTokens =
        readChunk("TTS_SECOND_CHUNK_TOKENS", defaults::TTS_SECOND_CHUNK_TOKENS);
    cfg.chunkTokens = readChunk("TTS_CHUNK_TOKENS", defaults::TTS_CHUNK_TOKENS);

    // Latency targets. Overridable, but they default to values derived from
    // the chunk sizes above, so leaving them alone keeps the contract coherent.
    cfg.fcP50Ms = static_cast<uint32_t>(
        envUlong("TTS_FC_P50_MS", defaults::TTS_FC_P50_MS));
    cfg.fcP99Ms = static_cast<uint32_t>(
        envUlong("TTS_FC_P99_MS", defaults::TTS_FC_P99_MS));
    cfg.scP99Ms = static_cast<uint32_t>(
        envUlong("TTS_SC_P99_MS", defaults::TTS_SC_P99_MS));
    cfg.tcP99Ms = static_cast<uint32_t>(
        envUlong("TTS_TC_P99_MS", defaults::TTS_TC_P99_MS));
    cfg.tc4P99Ms = static_cast<uint32_t>(
        envUlong("TTS_TC4_P99_MS", defaults::TTS_TC4_P99_MS));
    if (cfg.fcP50Ms == 0 || cfg.fcP99Ms < cfg.fcP50Ms) {
      throw std::runtime_error(
          "[Config] TTS_FC_P99_MS must be >= TTS_FC_P50_MS and both nonzero");
    }
    cfg.tokenizerPath = envString(
        "TTS_TOKENIZER_PATH", tokenizerPath(ModelType::LLAMA_3_1_8B_INSTRUCT));

    // Resolve the prompt-leading BOS. Explicit TTS_BOS_TOKEN wins; otherwise
    // read bos_token from the tokenizer_config.json beside the tokenizer, the
    // same source the LLM tokenizers use (llama_tokenizer.cpp:41). Auto-detect
    // is best-effort: a missing or malformed config leaves bosToken empty and
    // the prompt keeps its previous shape rather than failing startup.
    if (!envBool("TTS_ADD_BOS_TOKEN", defaults::TTS_ADD_BOS_TOKEN)) {
      cfg.bosToken.clear();
    } else {
      cfg.bosToken = envString("TTS_BOS_TOKEN", defaults::TTS_BOS_TOKEN);
      if (cfg.bosToken.empty() && !cfg.tokenizerPath.empty()) {
        const std::filesystem::path configPath =
            std::filesystem::path(cfg.tokenizerPath).parent_path() /
            "tokenizer_config.json";
        try {
          const auto tokenizerCfg =
              utils::tokenizers::getTokenizerConfig(configPath.string());
          if (tokenizerCfg.add_bos_token) {
            cfg.bosToken = tokenizerCfg.bos_token;
          }
        } catch (const std::exception& e) {
          TT_LOG_WARN(
              "[Config] TTS BOS auto-detect failed ({}): {}; prompt will have "
              "no leading BOS. Set TTS_BOS_TOKEN to fix.",
              configPath.string(), e.what());
        }
      }
    }
    if (cfg.bosToken.empty()) {
      TT_LOG_WARN(
          "[Config] TTS prompt has no leading BOS; the reference compiler "
          "prepends one (e.g. <|begin_of_text|>). Set TTS_BOS_TOKEN if this is "
          "not intended.");
    } else {
      TT_LOG_INFO("[Config] TTS prompt BOS = '{}'", cfg.bosToken);
    }
    cfg.voiceSampleRateHz = static_cast<uint32_t>(envUlong(
        "TTS_VOICE_SAMPLE_RATE_HZ", defaults::TTS_VOICE_SAMPLE_RATE_HZ));
    cfg.voiceChannels = static_cast<uint16_t>(
        envUlong("TTS_VOICE_CHANNELS", defaults::TTS_VOICE_CHANNELS));
    cfg.audioSampleRateHz = static_cast<uint32_t>(envUlong(
        "TTS_AUDIO_SAMPLE_RATE_HZ", defaults::TTS_AUDIO_SAMPLE_RATE_HZ));
    cfg.audioChannels = static_cast<uint16_t>(
        envUlong("TTS_AUDIO_CHANNELS", defaults::TTS_AUDIO_CHANNELS));

    cfg.encoderEnabled =
        envBool("TTS_ENCODER_ENABLED", defaults::TTS_ENCODER_ENABLED);
    cfg.maxNewTokens = static_cast<uint32_t>(
        envUlong("TTS_MAX_NEW_TOKENS", defaults::TTS_MAX_NEW_TOKENS));
    // Read strictly, like TTS_SPLIT_CHARS below: a typo must not turn the
    // limit off, or on with another value, without a word.
    auto readCount = [](const char* name, uint32_t fallback, uint32_t least,
                        const char* rule) {
      const char* v = std::getenv(name);
      if (!v || !*v) {
        return fallback;
      }
      const std::string text(v);
      uint32_t value = 0;
      const auto parsed =
          std::from_chars(text.data(), text.data() + text.size(), value);
      const bool isCount =
          std::all_of(text.begin(), text.end(),
                      [](unsigned char c) { return std::isdigit(c) != 0; }) &&
          parsed.ec == std::errc();
      if (!isCount || (value != 0 && value < least)) {
        throw std::runtime_error("[Config] " + std::string(name) + "=\"" +
                                 text + "\" must be " + rule);
      }
      return value;
    };
    cfg.maxNewTokensTextPercent = readCount(
        "TTS_MAX_NEW_TOKENS_TEXT_PERCENT",
        defaults::TTS_MAX_NEW_TOKENS_TEXT_PERCENT,
        defaults::TTS_MAX_NEW_TOKENS_TEXT_PERCENT_MIN,
        "0 (off) or a percentage of the estimate for the text, at least 100");
    cfg.maxNewTokensTextBase = readCount("TTS_MAX_NEW_TOKENS_TEXT_BASE",
                                         defaults::TTS_MAX_NEW_TOKENS_TEXT_BASE,
                                         0, "a number of speech tokens");
    // Read strictly. Taken the way the other counts are, "-1" wraps to a
    // limit no text reaches and a typo gives the default: both turn the
    // split off without a word. And a limit of a few characters is no limit
    // anyone means (see TTS_SPLIT_CHARS_MIN).
    cfg.splitChars = [] {
      const char* v = std::getenv("TTS_SPLIT_CHARS");
      if (!v || !*v) {
        return defaults::TTS_SPLIT_CHARS;
      }
      const std::string text(v);
      size_t value = 0;
      const auto parsed =
          std::from_chars(text.data(), text.data() + text.size(), value);
      const bool isCount =
          std::all_of(text.begin(), text.end(),
                      [](unsigned char c) { return std::isdigit(c) != 0; }) &&
          parsed.ec == std::errc();
      if (!isCount || (value != 0 && value < defaults::TTS_SPLIT_CHARS_MIN)) {
        throw std::runtime_error(
            "[Config] TTS_SPLIT_CHARS=\"" + text +
            "\" must be 0 (off) or a number of characters, at least " +
            std::to_string(defaults::TTS_SPLIT_CHARS_MIN));
      }
      return value;
    }();

    // Transport selection. Reject anything other than socket/tcp up front —
    // a typo here would otherwise silently fall back to shm and fail later
    // with a confusing descriptor error.
    auto readTransport = [](const char* var, const char* fallback) {
      const std::string v = envStringLower(var, fallback);
      if (v != "socket" && v != "tcp") {
        throw std::runtime_error("[Config] Unknown " + std::string(var) + "='" +
                                 v + "'; expected one of: socket, tcp");
      }
      return v;
    };
    cfg.encoderTransport =
        readTransport("TTS_ENCODER_TRANSPORT", defaults::TTS_ENCODER_TRANSPORT);
    cfg.decoderTransport =
        readTransport("TTS_DECODER_TRANSPORT", defaults::TTS_DECODER_TRANSPORT);

    cfg.encoderProxyHost =
        envString("TTS_ENCODER_PROXY_HOST", defaults::TTS_ENCODER_PROXY_HOST);
    cfg.decoderProxyHost =
        envString("TTS_DECODER_PROXY_HOST", defaults::TTS_DECODER_PROXY_HOST);
    cfg.encoderProxyPort = static_cast<uint16_t>(
        envUlong("TTS_ENCODER_PROXY_PORT", defaults::TTS_PROXY_PORT));
    cfg.decoderProxyPort = static_cast<uint16_t>(
        envUlong("TTS_DECODER_PROXY_PORT", defaults::TTS_PROXY_PORT));

    // A tcp transport with no host is a deployment mistake, not a default.
    // Fail at config time with the variable name rather than at connect time.
    if (cfg.encoderEnabled && cfg.encoderTransport == "tcp" &&
        cfg.encoderProxyHost.empty()) {
      throw std::runtime_error(
          "[Config] TTS_ENCODER_TRANSPORT=tcp requires TTS_ENCODER_PROXY_HOST");
    }
    if (cfg.decoderTransport == "tcp" && cfg.decoderProxyHost.empty()) {
      throw std::runtime_error(
          "[Config] TTS_DECODER_TRANSPORT=tcp requires TTS_DECODER_PROXY_HOST");
    }
    cfg.encoderSocketDescriptorPrefix =
        envString("TTS_ENCODER_SOCKET_DESCRIPTOR_PREFIX",
                  defaults::TTS_ENCODER_SOCKET_DESCRIPTOR_PREFIX);
    cfg.speechlmSocketDescriptorPrefix =
        envString("TTS_SPEECHLM_SOCKET_DESCRIPTOR_PREFIX",
                  defaults::TTS_SPEECHLM_SOCKET_DESCRIPTOR_PREFIX);
    cfg.decoderSocketDescriptorPrefix =
        envString("TTS_DECODER_SOCKET_DESCRIPTOR_PREFIX",
                  defaults::TTS_DECODER_SOCKET_DESCRIPTOR_PREFIX);

    if (const char* pairs = std::getenv("TTS_DECODER_SOCKET_PAIRS")) {
      cfg.decoderSocketPairs = parseTtsDecoderSocketPairs(pairs);
      if (cfg.decoderTransport != "socket") {
        throw std::runtime_error(
            "TTS_DECODER_SOCKET_PAIRS requires TTS_DECODER_TRANSPORT=socket");
      }
    }

    return cfg;
  }();
  return cached;
}

RunnerConfig workerRunnerConfig(size_t workerIndex) {
  switch (modelService()) {
    case ModelService::IMAGE: {
      auto cfg = imageEngineConfig();
      cfg.worker_id = workerIndex;
      cfg.visible_devices = visibleDevicesForWorker(workerIndex);
      return cfg;
    }
    case ModelService::TTS: {
      auto cfg = ttsEngineConfig();
      return cfg;
    }
    case ModelService::EMBEDDING:
      return EmbeddingConfig{};
    case ModelService::LLM:
    default:
      return blazeConfig();
  }
}

ModelType modelType() {
  static const ModelType cached = [] {
    // Derive model type from MODEL env var
    std::string m = envString("MODEL", defaults::MODEL);
    if (m == "moonshotai/Kimi-K2.6") return ModelType::KIMI_K2_6;
    if (m == "moonshotai/Kimi-K2.7-Code") return ModelType::KIMI_K2_7_CODE;
    if (m == "meta-llama/Llama-3.1-8B-Instruct")
      return ModelType::LLAMA_3_1_8B_INSTRUCT;
    if (m == "openai/gpt-oss-120b") return ModelType::GPT_OSS_120B;
    if (m == "MiniMaxAI/MiniMax-M2.7") return ModelType::MINIMAX_M2_7;
    if (m == "MiniMaxAI/MiniMax-M3") return ModelType::MINIMAX_M3;
    if (m == "zai-org/GLM-5.1") return ModelType::GLM_5_1;
    if (m == "zai-org/GLM-5.2") return ModelType::GLM_5_2;
    if (m == "deepseek-ai/DeepSeek-V4-Pro") return ModelType::DEEPSEEK_V4_PRO;
    return ModelType::DEEPSEEK_R1_0528;
  }();
  return cached;
}

Model model() {
  static const Model cached =
      modelFromString(envString("MODEL", defaults::MODEL));
  return cached;
}

LLMMode llmMode() {
  static const LLMMode cached =
      llmModeFromString(envStringLower("LLM_MODE", defaults::LLM_MODE));
  return cached;
}

size_t maxInFlightCount() {
  static const size_t cached = static_cast<size_t>(
      envUlong("MAX_IN_FLIGHT_COUNT", defaults::MAX_IN_FLIGHT_COUNT));
  return cached;
}

std::string socketHost() {
  static const std::string cached =
      envString("SOCKET_HOST", defaults::SOCKET_HOST);
  return cached;
}

uint16_t socketPort() {
  static const uint16_t cached =
      static_cast<uint16_t>(envUlong("SOCKET_PORT", defaults::SOCKET_PORT));
  return cached;
}

bool usePrefillGateway() {
  return envUlong("USE_PREFILL_GATEWAY",
                  defaults::USE_PREFILL_GATEWAY ? 1UL : 0UL) != 0UL;
}

namespace {
std::string getHostname() {
  std::string host(256, '\0');
  if (::gethostname(host.data(), host.size()) != 0) {
    return "unknown-host";
  }
  host.resize(std::strlen(host.c_str()));
  return host;
}
}  // namespace

std::string prefillServerId() {
  static const std::string cached = [] {
    std::string v = envString("PREFILL_SERVER_ID", defaults::PREFILL_SERVER_ID);
    if (!v.empty()) return v;
    return getHostname() + ":" + std::to_string(socketPort());
  }();
  return cached;
}

std::string logInstanceTag(int workerIndex) {
  // Role distinguishes the node: LLM_MODE for the LLM service, else the service
  // name. Worker subprocesses keep the base role and append their index, so a
  // merged log still separates "decode" vs "prefill" nodes and their
  // "decode-worker0" / "prefill-worker0" workers.
  std::string role = isLlmService() ? std::string(toString(llmMode()))
                                    : std::string(toString(modelService()));
  if (workerIndex >= 0) {
    role += "-worker" + std::to_string(workerIndex);
  }
  return role;
}

uint32_t prefillMaxInFlight() {
  return static_cast<uint32_t>(
      envUlong("PREFILL_MAX_IN_FLIGHT", defaults::PREFILL_MAX_IN_FLIGHT));
}

size_t maxQueueSize() {
  static const size_t cached =
      static_cast<size_t>(envUlong("MAX_QUEUE_SIZE", defaults::MAX_QUEUE_SIZE));
  return cached;
}

namespace {
std::atomic<size_t> maxSessionsCountOverride{0};
}

size_t maxSessionsCount() {
  size_t overrideVal = maxSessionsCountOverride.load(std::memory_order_relaxed);
  if (overrideVal > 0) {
    return overrideVal;
  }
  return static_cast<size_t>(
      envUlong("MAX_SESSIONS_COUNT", defaults::MAX_SESSIONS_COUNT));
}

void setMaxSessionsCount(size_t count) {
  maxSessionsCountOverride.store(count, std::memory_order_relaxed);
}

unsigned sessionEvictionRate() {
  return static_cast<unsigned>(
      envUlong("SESSION_EVICTION_RATE", defaults::SESSION_EVICTION_RATE));
}

size_t sessionEvictionCount() {
  return static_cast<size_t>(
      envUlong("SESSION_EVICTION_COUNT", defaults::SESSION_EVICTION_COUNT));
}

size_t maxTokensToPrefillOnDecode() {
  return static_cast<size_t>(
      envUlong("MAX_TOKENS_TO_PREFILL_ON_DECODE",
               defaults::MAX_TOKENS_TO_PREFILL_ON_DECODE));
}

namespace {

/** Extract a non-negative integer `max_position_embeddings` from a JSON node,
 *  if present. */
std::optional<size_t> readMaxPositionEmbeddings(const Json::Value& node) {
  if (!node.isObject() || !node.isMember("max_position_embeddings")) {
    return std::nullopt;
  }
  const Json::Value& v = node["max_position_embeddings"];
  if (v.isUInt64()) return static_cast<size_t>(v.asUInt64());
  if (v.isInt64()) {
    const int64_t x = v.asInt64();
    if (x > 0) return static_cast<size_t>(x);
  }
  return std::nullopt;
}

/** Resolve the model's max context length from its HF `config.json`
 *  (tokenizers/<MODEL>/config.json). Reads top-level `max_position_embeddings`
 *  first, then falls back to `text_config.max_position_embeddings` for
 *  multimodal wrapper configs (e.g. Kimi-K2.7-Code, MiniMax-M3). Returns
 *  `defaults::MAX_CONTEXT_LENGTH` when the file is missing, unreadable, or has
 *  no such field. */
size_t resolveMaxContextLength() {
  const std::string path = modelConfigPath();
  if (path.empty()) {
    TT_LOG_WARN(
        "[Config] Model config.json not found for MODEL; using default "
        "MAX_CONTEXT_LENGTH={}",
        defaults::MAX_CONTEXT_LENGTH);
    return defaults::MAX_CONTEXT_LENGTH;
  }
  std::ifstream in(path);
  if (!in) {
    TT_LOG_WARN(
        "[Config] Could not open {}; using default MAX_CONTEXT_LENGTH={}", path,
        defaults::MAX_CONTEXT_LENGTH);
    return defaults::MAX_CONTEXT_LENGTH;
  }
  Json::Value root;
  Json::CharReaderBuilder builder;
  std::string errs;
  if (!Json::parseFromStream(builder, in, &root, &errs)) {
    TT_LOG_WARN(
        "[Config] Failed to parse {}: {}; using default MAX_CONTEXT_LENGTH={}",
        path, errs, defaults::MAX_CONTEXT_LENGTH);
    return defaults::MAX_CONTEXT_LENGTH;
  }
  if (auto v = readMaxPositionEmbeddings(root)) return *v;
  if (auto v = readMaxPositionEmbeddings(root["text_config"])) return *v;
  TT_LOG_WARN(
      "[Config] {} has no max_position_embeddings field; using default "
      "MAX_CONTEXT_LENGTH={}",
      path, defaults::MAX_CONTEXT_LENGTH);
  return defaults::MAX_CONTEXT_LENGTH;
}

}  // namespace

size_t maxContextLength() {
  // MAX_CONTEXT_LENGTH env wins so operators can shrink/expand the window
  // without editing weights; otherwise honor the model card's
  // max_position_embeddings so the default automatically tracks whatever
  // MODEL is currently deployed.
  static const size_t cached = [] {
    const char* v = std::getenv("MAX_CONTEXT_LENGTH");
    if (v && *v) {
      try {
        return static_cast<size_t>(std::stoul(v));
      } catch (const std::exception&) {
        TT_LOG_WARN(
            "[Config] MAX_CONTEXT_LENGTH={} is not a valid unsigned integer; "
            "falling back to model config.json",
            v);
      }
    }
    return resolveMaxContextLength();
  }();
  return cached;
}

size_t maxISL() {
  static const size_t cached =
      static_cast<size_t>(envUlong("MAX_ISL", defaults::MAX_ISL));
  return cached;
}

size_t taskQueueMaxMsgSize() {
  static const size_t cached = maxContextLength() * sizeof(uint32_t) +
                               defaults::MAX_SEQUENCE_NON_TOKEN_BYTES;
  return cached;
}

size_t minTokensToCopy() {
  static const size_t cached = static_cast<size_t>(
      envUlong("MIN_TOKENS_TO_COPY", defaults::MIN_TOKENS_TO_COPY));
  return cached;
}

size_t prefixCacheBlockSize() {
  static const size_t cached = []() {
    return kvCacheSizeFromEnv("KV_CACHE_BLOCK_SIZE",
                              defaults::PREFIX_CACHE_BLOCK_SIZE);
  }();
  return cached;
}

size_t prefixCacheFirstBlockSize() {
  static const size_t cached = []() {
    return kvCacheSizeFromEnv("KV_CACHE_FIRST_BLOCK_SIZE",
                              defaults::PREFIX_CACHE_FIRST_BLOCK_SIZE);
  }();
  return cached;
}

float prefixCacheHitThreshold() {
  const unsigned long val = envUlong("PREFIX_CACHE_HIT_THRESHOLD",
                                     defaults::PREFIX_CACHE_HIT_THRESHOLD);
  if (val > 100) {
    TT_LOG_WARN(
        "[Config] PREFIX_CACHE_HIT_THRESHOLD={} out of range [0,100], "
        "using {}",
        val, defaults::PREFIX_CACHE_HIT_THRESHOLD);
    return static_cast<float>(defaults::PREFIX_CACHE_HIT_THRESHOLD);
  }
  return static_cast<float>(val);
}

bool useFastMode() {
  return envUlong("USE_FAST_MODE", defaults::USE_FAST_MODE);
}

bool enableMigration() {
  return envBool("ENABLE_MIGRATION", defaults::ENABLE_MIGRATION);
}

bool prefillUseRemoteKvManager() {
  return envBool("PREFILL_USE_REMOTE_KV_MANAGER",
                 defaults::PREFILL_USE_REMOTE_KV_MANAGER);
}

std::string migrationCmdQueueName() {
  return envString("MIGRATION_CMD_QUEUE_NAME",
                   defaults::MIGRATION_CMD_QUEUE_NAME);
}

std::string migrationTableQueueName() {
  return envString("MIGRATION_TABLE_QUEUE_NAME",
                   defaults::MIGRATION_TABLE_QUEUE_NAME);
}

std::string migrationRespQueueName() {
  return envString("MIGRATION_RESP_QUEUE_NAME",
                   defaults::MIGRATION_RESP_QUEUE_NAME);
}

std::string prefillAckChannelName() {
  return envString("PREFILL_ACK_CHANNEL_NAME",
                   defaults::PREFILL_ACK_CHANNEL_NAME);
}

std::string kafkaBrokers() {
  return envString("KAFKA_BROKERS", defaults::KAFKA_BROKERS);
}

std::string kafkaOffloadTopicName() {
  return envString("KAFKA_OFFLOAD_TOPIC_NAME",
                   defaults::KAFKA_OFFLOAD_TOPIC_NAME);
}

std::string kafkaMigrationRequestTopic() {
  return envString("KAFKA_MIGRATION_REQUEST_TOPIC",
                   defaults::KAFKA_MIGRATION_REQUEST_TOPIC);
}

std::string kafkaMigrationAckTopic() {
  return envString("KAFKA_MIGRATION_ACK_TOPIC",
                   defaults::KAFKA_MIGRATION_ACK_TOPIC);
}

uint32_t migrationPrefillEndpointId() {
  return static_cast<uint32_t>(
      envUlong("MIGRATION_PREFILL_ENDPOINT_ID",
               defaults::MIGRATION_PREFILL_ENDPOINT_ID));
}

uint32_t migrationDecodeEndpointId() {
  return static_cast<uint32_t>(envUlong(
      "MIGRATION_DECODE_ENDPOINT_ID", defaults::MIGRATION_DECODE_ENDPOINT_ID));
}

std::string kafkaGroupId() {
  return envString("KAFKA_GROUP_ID", defaults::KAFKA_GROUP_ID);
}
unsigned sessionAllocationMaxRetries() {
  return static_cast<unsigned>(
      envUlong("SESSION_ALLOCATION_MAX_RETRIES",
               defaults::SESSION_ALLOCATION_MAX_RETRIES));
}

bool dynamoEndpointEnabled() {
  return envBool("DYNAMO_ENDPOINT_ENABLED", defaults::DYNAMO_ENDPOINT_ENABLED);
}

bool dynamoRoutingEnabled() {
  return envBool("DYNAMO_ROUTING", defaults::DYNAMO_ROUTING);
}

std::string dynamoBindHost() {
  return envString("DYNAMO_BIND_HOST", defaults::DYNAMO_BIND_HOST);
}

uint16_t dynamoBindPort() {
  const unsigned long port =
      envUlong("DYNAMO_BIND_PORT", defaults::DYNAMO_BIND_PORT);
  if (port > 65535) {
    TT_LOG_WARN(
        "[Config] DYNAMO_BIND_PORT={} is out of range [0, 65535], using "
        "default={}",
        port, defaults::DYNAMO_BIND_PORT);
    return defaults::DYNAMO_BIND_PORT;
  }
  return static_cast<uint16_t>(port);
}

std::string dynamoEtcdEndpoints() {
  // Prefer DYNAMO_ETCD_ENDPOINTS (cpp_server-specific). Fall back to
  // ETCD_ENDPOINTS — Dynamo's Rust runtime reads the same name, so a single
  // export propagates to both processes when start_dynamo.sh wires them
  // together.
  if (const char* v = std::getenv("DYNAMO_ETCD_ENDPOINTS"); v && *v) {
    return v;
  }
  if (const char* v = std::getenv("ETCD_ENDPOINTS"); v && *v) {
    return v;
  }
  return defaults::DYNAMO_ETCD_ENDPOINTS;
}

std::string specDecodeMode() {
  return envString("SPEC_DECODE_MODE", defaults::SPEC_DECODE_MODE);
}

uint32_t blazeNumberOfPipelineStages() {
  return static_cast<uint32_t>(envUlong("BLAZE_NUMBER_OF_PIPELINE_STAGES",
                                        resolveBlazeNumberOfPipelineStages()));
}

size_t specLevel() {
  auto val = static_cast<size_t>(envUlong("SPEC_LEVEL", defaults::SPEC_LEVEL));
  return val;
}

int64_t dynamoEtcdLeaseTtlSecs() {
  const char* v = std::getenv("DYNAMO_ETCD_LEASE_TTL_SECS");
  if (!v || !*v) return defaults::DYNAMO_ETCD_LEASE_TTL_SECS;
  try {
    return std::stoll(v);
  } catch (const std::exception&) {
    return defaults::DYNAMO_ETCD_LEASE_TTL_SECS;
  }
}

std::string dynamoNamespace() {
  return envString("DYNAMO_NAMESPACE", defaults::DYNAMO_NAMESPACE);
}

std::string dynamoComponent() {
  return envString("DYNAMO_COMPONENT", defaults::DYNAMO_COMPONENT);
}

std::string dynamoEndpointName() {
  return envString("DYNAMO_ENDPOINT_NAME", defaults::DYNAMO_ENDPOINT_NAME);
}

std::string dynamoDiscoveryBackend() {
  return envString("DYNAMO_DISCOVERY_BACKEND",
                   defaults::DYNAMO_DISCOVERY_BACKEND);
}

std::string dynamoKubeApiServer() {
  if (const char* v = std::getenv("DYNAMO_KUBE_API_SERVER"); v && *v) {
    return v;
  }
  const char* host = std::getenv("KUBERNETES_SERVICE_HOST");
  if (host && *host) {
    const char* port = std::getenv("KUBERNETES_SERVICE_PORT");
    const std::string portStr = (port && *port) ? port : "443";
    return "https://" + std::string(host) + ":" + portStr;
  }
  // DNS fallback
  return "https://kubernetes.default.svc";
}

std::string dynamoKubeTokenPath() {
  return envString("DYNAMO_KUBE_TOKEN_PATH", defaults::DYNAMO_KUBE_TOKEN_PATH);
}

bool dynamoKubeValidateCert() {
  return envBool("DYNAMO_KUBE_VALIDATE_CERT",
                 defaults::DYNAMO_KUBE_VALIDATE_CERT);
}

std::string dynamoPodName() { return envString("POD_NAME", ""); }

std::string dynamoPodUid() { return envString("POD_UID", ""); }

std::string dynamoPodNamespace() {
  if (const char* v = std::getenv("POD_NAMESPACE"); v && *v) {
    return v;
  }
  std::ifstream f(defaults::DYNAMO_KUBE_NAMESPACE_PATH);
  if (f) {
    std::string ns;
    std::getline(f, ns);
    while (!ns.empty() && std::isspace(static_cast<unsigned char>(ns.back()))) {
      ns.pop_back();
    }
    return ns;
  }
  return "";
}

/**
 * Mooncake KV Migration configuration.
 */
unsigned kvMigrationTimeoutMs() {
  return static_cast<unsigned>(
      envUlong("KV_MIGRATION_TIMEOUT_MS", defaults::KV_MIGRATION_TIMEOUT_MS));
}

unsigned kvMigrationSweepIntervalMs() {
  return static_cast<unsigned>(
      envUlong("KV_MIGRATION_SWEEP_INTERVAL_MS",
               defaults::KV_MIGRATION_SWEEP_INTERVAL_MS));
}

unsigned kvMigrationDrainPollMs() {
  return static_cast<unsigned>(envUlong("KV_MIGRATION_DRAIN_POLL_MS",
                                        defaults::KV_MIGRATION_DRAIN_POLL_MS));
}

}  // namespace tt::config
