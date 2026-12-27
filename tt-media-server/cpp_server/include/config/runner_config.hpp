// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <variant>
#include <vector>

#include "config/defaults.hpp"
#include "config/types.hpp"
#include "config/tts_decoder_config.hpp"

namespace tt::config {

size_t maxContextLength();

struct RunnerConfigBase {
  ModelRunnerType runner_type = ModelRunnerType::MOCK;
};

/** Shared fields for media runners (image, TTS). Mirrors the
 *  device/weight knobs from tt-media-server's `config/settings.py`. */
struct MediaRunnerConfigBase : RunnerConfigBase {
  size_t worker_id = 0;
  size_t max_batch_size = 1;
  // 2-D {rows, cols}. rows > 1 enables tensor parallelism.
  std::vector<size_t> device_mesh_shape{1, 1};
  bool is_galaxy = false;
  // Device type string (e.g. "galaxy", "bh-galaxy", "n150").
  std::string device;
  // Empty = use the HF Hub default repo for the active runner.
  std::string model_weights_path;
  unsigned weights_distribution_timeout_seconds = 1800;
  std::string visible_devices;
};

// Config for the blaze decode/prefill runners. Carries the scheduler/pipeline
// knobs the runners, scheduler factory, and blaze_utils need, populated from
// the env-backed `tt::config::` accessors by `blazeConfig()`. Consumers read
// these fields instead of reaching into the global accessors directly.
struct BlazeConfig : RunnerConfigBase {
  // Sizing & timeouts
  size_t maxUsers = defaults::PM_MAX_USERS;
  unsigned warmupTimeoutMs = defaults::WARMUP_TIMEOUT_MS;
  unsigned outputHangTimeoutMs = defaults::OUTPUT_HANG_TIMEOUT_MS;

  // Scheduler params (decode + prefill)
  uint32_t modelNumLayers = defaults::MODEL_NUM_LAYERS;
  uint32_t prefillChunkSize = defaults::PREFILL_CHUNK_SIZE;
  bool enableMigration = defaults::ENABLE_MIGRATION;
  // Route the PrefillScheduler's cross-endpoint (P->D) KV migration through
  // the Kafka-backed RemoteKVManagerAdapter (composed with a shmem/mock
  // loopback for migrate() calls the adapter cannot service). Only effective
  // when enableMigration is also true and the binary was built with
  // KAFKA_ENABLED=ON; toggling it on a non-Kafka build fails loudly at
  // scheduler construction rather than silently downgrading to the shmem
  // path. See makeMigrationClientInterface in blaze_utils.hpp.
  bool prefillUseRemoteKvManager = defaults::PREFILL_USE_REMOTE_KV_MANAGER;
  uint32_t migrationPrefillEndpointId = defaults::MIGRATION_PREFILL_ENDPOINT_ID;
  uint32_t migrationDecodeEndpointId = defaults::MIGRATION_DECODE_ENDPOINT_ID;
  std::string specDecodeMode = defaults::SPEC_DECODE_MODE;
  size_t specLevel = defaults::SPEC_LEVEL;
  uint32_t blazeNumberOfPipelineStages =
      defaults::BLAZE_NUMBER_OF_PIPELINE_STAGES;

  // Pipeline / channel config
  std::string blazeSocketDescriptorPrefix;
  unsigned pmConnectTimeoutMs = defaults::PM_CONNECT_TIMEOUT_MS;
  std::string wireFormat = defaults::WIRE_FORMAT;
  std::string prefillAckChannelName = defaults::PREFILL_ACK_CHANNEL_NAME;
  std::string migrationCmdQueueName = defaults::MIGRATION_CMD_QUEUE_NAME;
  std::string migrationTableQueueName = defaults::MIGRATION_TABLE_QUEUE_NAME;
  std::string migrationRespQueueName = defaults::MIGRATION_RESP_QUEUE_NAME;

  // Mock pipeline knobs
  unsigned numPipelineStages = defaults::MOCK_PIPELINE_STAGES;
  unsigned mockStageLatencyUs = defaults::MOCK_STAGE_LATENCY_US;
  unsigned mockPrefillLatencyMs = defaults::MOCK_PREFILL_CHUNK_LATENCY_MS;
  unsigned mockDecodeTokenId = defaults::MOCK_DECODE_TOKEN_ID;

  // Generation fallbacks read by blaze_utils
  size_t maxContextLength = defaults::MAX_CONTEXT_LENGTH;
};

struct EmbeddingConfig : RunnerConfigBase {};

struct ImageConfig : MediaRunnerConfigBase {
  ImageConfig() { runner_type = ModelRunnerType::TT_SDXL_GENERATE; }

  size_t imageWidth = 1024;
  size_t imageHeight = 1024;
};

struct TtsConfig : RunnerConfigBase {
  TtsConfig() { runner_type = ModelRunnerType::TT_TTS; }

  // Scheduler batching. maxBatchSize is B (chunks mid-flight); pageWidth is m
  // (rows per fused H2D page). 0 means "m follows B". See defaults.hpp.
  size_t maxBatchSize = defaults::TTS_MAX_BATCH_SIZE;
  size_t pageWidth = defaults::TTS_PAGE_WIDTH;

  // Scheduler lifecycle and capacity.
  size_t maxUsers = defaults::PM_MAX_USERS;
  unsigned connectTimeoutMs = defaults::PM_CONNECT_TIMEOUT_MS;
  unsigned outputHangTimeoutMs = defaults::OUTPUT_HANG_TIMEOUT_MS;

  // Parent/worker IPC queue capacities.
  size_t taskQueueCapacity = defaults::MAX_QUEUE_SIZE;
  size_t audioQueueCapacity = defaults::TTS_AUDIO_QUEUE_CAPACITY;
  size_t cancelQueueCapacity = defaults::CANCEL_QUEUE_CAPACITY;

  // Tokenizers the main process builds at start-up and shares between its
  // HTTP threads for prompt preparation (TTS_PREPROCESS_TOKENIZERS).
  size_t preprocessTokenizers = defaults::TTS_PREPROCESS_TOKENIZERS;

  // Chunk contract shared by the API, runner, and scheduler. Three sizes: the
  // first chunk is short so audio starts quickly, the second is transitional,
  // and the third onward is steady state. See defaults.hpp for the ramp.
  uint32_t firstChunkTokens = defaults::TTS_FIRST_CHUNK_TOKENS;
  uint32_t secondChunkTokens = defaults::TTS_SECOND_CHUNK_TOKENS;
  uint32_t chunkTokens = defaults::TTS_CHUNK_TOKENS;

  // Latency targets. fcP50/fcP99 are measured from request arrival; the rest
  // are inter-chunk arrival deadlines for the 2nd, 3rd and 4th+ chunks.
  // Defaults are derived from the chunk sizes and the withheld audio.
  uint32_t fcP50Ms = defaults::TTS_FC_P50_MS;
  uint32_t fcP99Ms = defaults::TTS_FC_P99_MS;
  uint32_t scP99Ms = defaults::TTS_SC_P99_MS;
  uint32_t tcP99Ms = defaults::TTS_TC_P99_MS;
  uint32_t tc4P99Ms = defaults::TTS_TC4_P99_MS;

  // Speech sampling, sent to blaze on every submit. Process-wide: the TTS API
  // has no per-request sampling, so these apply to every request.
  // See defaults::TTS_TEMPERATURE and friends.
  float temperature = defaults::TTS_TEMPERATURE;
  float topP = defaults::TTS_TOP_P;
  uint32_t topK = defaults::TTS_TOP_K;
  float repetitionPenalty = defaults::TTS_REPETITION_PENALTY;
  float frequencyPenalty = defaults::TTS_FREQUENCY_PENALTY;

  // Tokenizer for the SpeechLM backbone, including TTS audio/speech tokens.
  std::string tokenizerPath;

  // Audio format contract for the TTS voice encoder and decoder.
  uint32_t voiceSampleRateHz = defaults::TTS_VOICE_SAMPLE_RATE_HZ;
  uint16_t voiceChannels = defaults::TTS_VOICE_CHANNELS;
  uint32_t audioSampleRateHz = defaults::TTS_AUDIO_SAMPLE_RATE_HZ;
  uint16_t audioChannels = defaults::TTS_AUDIO_CHANNELS;

  // When false the voice encoder pipeline is not constructed at all, so no
  // encoder descriptor is read from /dev/shm. See
  // defaults::TTS_ENCODER_ENABLED.
  bool encoderEnabled = defaults::TTS_ENCODER_ENABLED;

  // 0 = leave the engine's TtsSchedulerParams::max_new_tokens default alone.
  // See defaults::TTS_MAX_NEW_TOKENS.
  uint32_t maxNewTokens = defaults::TTS_MAX_NEW_TOKENS;

  // Limit on speech tokens that follows the text: base + percent % of the
  // estimate for the text, per request (per piece of a split text). Percent
  // 0 = off. See defaults::TTS_MAX_NEW_TOKENS_TEXT_PERCENT.
  uint32_t maxNewTokensTextPercent = defaults::TTS_MAX_NEW_TOKENS_TEXT_PERCENT;
  uint32_t maxNewTokensTextBase = defaults::TTS_MAX_NEW_TOKENS_TEXT_BASE;

  // Longest text sent to the model as one request; longer texts are split
  // into pieces on one stream. 0 = off. See defaults::TTS_SPLIT_CHARS.
  size_t splitChars = defaults::TTS_SPLIT_CHARS;

  // Literal BOS token prepended to the compiled prompt; empty = none.
  // Resolved in ttsEngineConfig(). See defaults::TTS_BOS_TOKEN.
  std::string bosToken;

  // "socket" (local shm) or "tcp" (remote codec behind a tts_socket_proxy).
  // See defaults::TTS_ENCODER_TRANSPORT. Validated in ttsEngineConfig().
  std::string encoderTransport = defaults::TTS_ENCODER_TRANSPORT;
  std::string decoderTransport = defaults::TTS_DECODER_TRANSPORT;

  // tts_socket_proxy endpoints; only read when the transport above is "tcp".
  std::string encoderProxyHost = defaults::TTS_ENCODER_PROXY_HOST;
  std::string decoderProxyHost = defaults::TTS_DECODER_PROXY_HOST;
  uint16_t encoderProxyPort = defaults::TTS_PROXY_PORT;
  uint16_t decoderProxyPort = defaults::TTS_PROXY_PORT;

  // Socket descriptor prefixes written by the model launcher into /dev/shm.
  std::string encoderSocketDescriptorPrefix =
      defaults::TTS_ENCODER_SOCKET_DESCRIPTOR_PREFIX;
  std::string speechlmSocketDescriptorPrefix =
      defaults::TTS_SPEECHLM_SOCKET_DESCRIPTOR_PREFIX;
  // Empty preserves the legacy single decoder prefix. List size is decoder count.
  std::vector<TtsDecoderSocketPair> decoderSocketPairs;
  std::string decoderSocketDescriptorPrefix =
      defaults::TTS_DECODER_SOCKET_DESCRIPTOR_PREFIX;
};

using RunnerConfig =
    std::variant<BlazeConfig, EmbeddingConfig, ImageConfig, TtsConfig>;

}  // namespace tt::config
