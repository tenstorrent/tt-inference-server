// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <cstddef>
#include <cstdint>

namespace tt::config::defaults {

/**
 * Default values when the corresponding environment variable is not set or
 * empty. Environment variables override these when present.
 */

constexpr const char* DEVICE_IDS = "(0)";
constexpr const char* MODEL_SERVICE = "llm";
constexpr unsigned MAX_BATCH_DELAY_TIME_MS = 5;
constexpr const char* TT_PYTHON_PATH = "..";
constexpr const char* LLM_MODE = "regular";  // "regular", "prefill", "decode"
constexpr const char* SOCKET_HOST = "localhost";
constexpr uint16_t SOCKET_PORT = 9000;

// PrefillGateway integration. When true, decode connects as CLIENT to the
// gateway and prefill listens as SERVER for the gateway to dial in.
constexpr bool USE_PREFILL_GATEWAY = false;
// Stable identity sent in PrefillRegistrationMessage; empty -> "<host>:<port>".
constexpr const char* PREFILL_SERVER_ID = "";
// Capacity hint sent to the gateway. 0 = unlimited.
constexpr uint32_t PREFILL_MAX_IN_FLIGHT = 0;

constexpr size_t MAX_QUEUE_SIZE = 1000;
constexpr const char* LLM_DEVICE_BACKEND =
    "mock_scheduler";  // "mock_pipeline", "mock_scheduler", or
                       // "pipeline_manager"
constexpr size_t MAX_IN_FLIGHT_COUNT = 32;
constexpr size_t MAX_SESSIONS_COUNT = 128;
constexpr unsigned SESSION_EVICTION_RATE = 90;
constexpr size_t SESSION_EVICTION_COUNT = 10;
constexpr size_t MAX_TOKENS_TO_PREFILL_ON_DECODE = 1000;
constexpr size_t MAX_CONTEXT_LENGTH = 131072;  // 128k
constexpr size_t MAX_ISL = 256000;  // 2000k (max input sequence length)
constexpr size_t MIN_TOKENS_TO_COPY =
    1024;  // min matched tokens to justify slot copy
constexpr size_t PREFIX_CACHE_BLOCK_SIZE = 32;
constexpr size_t PREFIX_CACHE_FIRST_BLOCK_SIZE = 128;
constexpr unsigned PREFIX_CACHE_HIT_THRESHOLD = 40;
constexpr bool USE_FAST_MODE = false;
constexpr bool ENABLE_MIGRATION = false;
// PrefillScheduler drives cross-endpoint (P->D) KV migration via the
// Kafka-backed RemoteKVManagerAdapter
constexpr bool PREFILL_USE_REMOTE_KV_MANAGER = false;
constexpr const char* MIGRATION_CMD_QUEUE_NAME = "mig_ep0_cmd";
constexpr const char* MIGRATION_TABLE_QUEUE_NAME = "mig_ep0_table";
constexpr const char* MIGRATION_RESP_QUEUE_NAME = "mig_ep0_resp";
constexpr uint32_t MIGRATION_PREFILL_ENDPOINT_ID = 0;
constexpr uint32_t MIGRATION_DECODE_ENDPOINT_ID = 1;
constexpr const char* PREFILL_ACK_CHANNEL_NAME = "tt_prefill_layer_acks";
constexpr const char* KAFKA_BROKERS = "localhost:9092";
constexpr const char* KAFKA_OFFLOAD_TOPIC_NAME = "session-offload";
constexpr const char* KAFKA_GROUP_ID = "migration-workers";
constexpr const char* KAFKA_MIGRATION_REQUEST_TOPIC = "kv-migration-requests";
constexpr const char* KAFKA_MIGRATION_ACK_TOPIC = "kv-migration-acks";

// Mooncake KV Migration configuration.
constexpr unsigned KV_MIGRATION_TIMEOUT_MS = 60000;
constexpr unsigned KV_MIGRATION_SWEEP_INTERVAL_MS = 5000;
constexpr unsigned KV_MIGRATION_DRAIN_POLL_MS = 100;

constexpr unsigned SESSION_ALLOCATION_MAX_RETRIES = 15;

constexpr const char* SPEC_DECODE_MODE = "none";
constexpr size_t SPEC_LEVEL = 1;

// Number of pipeline stages of the Blaze Decode model.
constexpr uint32_t BLAZE_NUMBER_OF_PIPELINE_STAGES = 64;

constexpr const char* TT_TASK_QUEUE = "tt_tasks";
constexpr const char* TT_RESULT_QUEUE = "tt_results";
constexpr const char* TT_CANCEL_QUEUE = "tt_cancels";
constexpr const char* TT_MEDIA_TASK_QUEUE = "tt_media_tasks";
constexpr const char* TT_MEDIA_RESULT_QUEUE = "tt_media_results";
constexpr const char* TT_WARMUP_SIGNALS_QUEUE = "tt_warmup_signals";
constexpr const char* TT_MEMORY_REQUEST_QUEUE = "tt_mem_requests";
constexpr const char* TT_MEMORY_RESULT_QUEUE = "tt_mem_results";
constexpr const char* TT_WORKER_METRICS_SHM = "/tt_worker_metrics";
constexpr uint32_t MODEL_NUM_LAYERS = 61;
constexpr uint32_t PREFILL_CHUNK_SIZE = 5120;
constexpr unsigned PM_CONNECT_TIMEOUT_MS = 30000;
constexpr size_t PM_MAX_USERS = 128;
constexpr unsigned WARMUP_TIMEOUT_MS = 150000;
/**
 * Max time (ms) the runner may go without producing a model output while at
 * least one request is in flight before it self-terminates the worker
 * process. Self-terminating lets the infrastructure monitoring stack notice
 * the crash and restart the server instead of hanging silently.
 */
constexpr unsigned OUTPUT_HANG_TIMEOUT_MS = 150000;

constexpr const char* MODEL = "deepseek-ai/DeepSeek-R1-0528";
constexpr const char* WIRE_FORMAT = "blaze";

constexpr const char* SERVER_HOST = "0.0.0.0";
constexpr uint16_t SERVER_PORT = 8000;
constexpr size_t MAX_CONNECTIONS = 100000;
constexpr size_t IDLE_CONNECTION_TIMEOUT_S = 3600;
constexpr size_t CLIENT_MAX_BODY_BYTES = 100 * 1024 * 1024;  // 100 MB
constexpr size_t LOG_FILE_MAX_BYTES = 50 * 1024 * 1024;      // 50 MB
constexpr size_t LOG_FILE_MAX_COUNT = 5;
constexpr size_t EMBEDDING_MAX_PIPE_BYTES = 100 * 1024 * 1024;  // 100 MB
// Lower bound used when CALLBACK_POOL_THREADS env is unset or 0; preserves
// the legacy default (16) for small (1-16 worker) deployments.
constexpr size_t CALLBACK_POOL_THREADS_MIN = 16;
// Safety ceiling for the dispatch thread pool to avoid pathological configs
// (e.g. accidental CALLBACK_POOL_THREADS=100000).
constexpr size_t CALLBACK_POOL_THREADS_MAX = 32;
constexpr unsigned WORKER_STOP_TIMEOUT_MS = 500;
constexpr unsigned SHUTDOWN_POLL_MS = 50;

// IPC queue capacities
constexpr size_t RESULT_QUEUE_CAPACITY = 65536;
constexpr size_t CANCEL_QUEUE_CAPACITY = 1024;
constexpr size_t MEMORY_QUEUE_CAPACITY = 128;

// IPC message sizes
constexpr size_t MAX_SEQUENCE_NON_TOKEN_BYTES = 4096;
constexpr size_t TASK_QUEUE_MAX_MSG_SIZE =
    MAX_CONTEXT_LENGTH * sizeof(uint32_t) + MAX_SEQUENCE_NON_TOKEN_BYTES;
constexpr size_t MEMORY_REQUEST_MAX_MSG_SIZE = 256;
constexpr size_t MEMORY_RESULT_MAX_MSG_SIZE = 4096;

// Shared memory slot buffer constants
constexpr int SHM_SLOTS = 64;
constexpr int PREFILL_MAX_TOKEN_IDS = 131072;  // upper bound for prefill prompt
constexpr int DECODE_MAX_TOKEN_IDS = 1;

// Dynamo backend (TCP `generate` endpoint that registers with NVIDIA Dynamo
// frontends). All defaults are overridable via env vars; the endpoint is
// off unless DYNAMO_ENDPOINT_ENABLED=1.
constexpr bool DYNAMO_ENDPOINT_ENABLED = false;
// When true, Dynamo owns prefill/decode routing and prefill-first
// disaggregation is enabled (etcd discovers decode; ZMQ reserves slots).
constexpr bool DYNAMO_ROUTING = false;
constexpr const char* DYNAMO_BIND_HOST = "0.0.0.0";
constexpr uint16_t DYNAMO_BIND_PORT = 0;  // 0 = OS-assigned ephemeral port.
constexpr const char* DYNAMO_NAMESPACE = "default";
constexpr const char* DYNAMO_COMPONENT = "backend";
constexpr const char* DYNAMO_ENDPOINT_NAME = "generate";
constexpr const char* DYNAMO_DISCOVERY_BACKEND = "etcd";

// Discovery: etcd endpoint for Dynamo's KVStoreDiscovery.
constexpr const char* DYNAMO_ETCD_ENDPOINTS = "http://etcd:2379/";
// Lease TTL for instance + MDC entries in etcd. The keep-alive thread
// refreshes the lease at half this interval so a missed tick doesn't trip
// the reaper.
constexpr int64_t DYNAMO_ETCD_LEASE_TTL_SECS = 10;

// Standard in-cluster ServiceAccount mount paths.
constexpr const char* DYNAMO_KUBE_TOKEN_PATH =
    "/var/run/secrets/kubernetes.io/serviceaccount/token";
constexpr const char* DYNAMO_KUBE_NAMESPACE_PATH =
    "/var/run/secrets/kubernetes.io/serviceaccount/namespace";
// Validate the API server's TLS certificate using mounted ServiceAccount CA.
constexpr bool DYNAMO_KUBE_VALIDATE_CERT = true;

constexpr unsigned MOCK_PREFILL_CHUNK_LATENCY_MS = 1353;
constexpr unsigned MOCK_STAGE_LATENCY_US = 44;
constexpr uint32_t MOCK_PIPELINE_STAGES = 64;
constexpr uint32_t MOCK_PREFILL_CHUNK_SIZE = 24;
constexpr unsigned MOCK_DECODE_TOKEN_ID = 12345;

// Text-to-speech scheduler defaults.
// B: how many audio chunks may be mid-flight on SpeechLM at once. Bounded by
// TTS_MAX_USERS (one KV slot per concurrent chunk), not by the wire.
constexpr size_t TTS_MAX_BATCH_SIZE = 1;
// m: rows per fused SpeechLM H2D page, one distinct user per row. Independent
// of B — filling a P-stage device pipeline wants ~P pages in flight, i.e.
// B >= P * m — so this has its own env var (TTS_PAGE_WIDTH). 0 means "follow
// TTS_MAX_BATCH_SIZE", which reproduces the behaviour from before the two
// knobs were split.
constexpr size_t TTS_PAGE_WIDTH = 0;
// Hard limit on m: pipeline::MAX_PAGE_ROWS == 16 (the wire carries 8 or 16
// rows, the engine's TTS_WIRE_ROWS, default 8, which must match the device and
// be at least m). Mirrored here (rather than included) so this header stays
// engine-agnostic; blaze_tts_scheduler_factory.cpp static_asserts the two
// against each other.
constexpr size_t TTS_PAGE_WIDTH_MAX = 16;
// With TTS_PAGE_WIDTH=0, m follows TTS_MAX_BATCH_SIZE up to the default 8-row
// wire only; a 16-row page is always asked for by name.
constexpr size_t TTS_PAGE_WIDTH_FOLLOW_MAX = 8;
constexpr size_t TTS_AUDIO_QUEUE_CAPACITY = 1024;
// Tokenizers shared by the HTTP threads for prompt preparation, built in
// parallel before the server listens. A request holds one for one encode
// (about 2 ms): 32 keep a warm burst of about 500 requests queueing for about
// 35 ms at most, and are still fewer than the one per HTTP thread they replace.
constexpr size_t TTS_PREPROCESS_TOKENIZERS = 32;
// Chunk ramp. The v2 contract sends a short first chunk to get audio out
// quickly, a transitional second chunk, then a steady size. Each is separate
// because the deadline a chunk earns is the audio it RETURNS, and the first
// two return less than steady state.
//   17 tok = 0.34 s generated, 0.12 s withheld -> 0.22 s returned
//   32 tok = 0.64 s generated, 0.24 s withheld -> 0.40 s returned
//   48 tok = 0.96 s generated, 0.24 s withheld -> 0.72 s returned
constexpr uint32_t TTS_FIRST_CHUNK_TOKENS = 17;
constexpr uint32_t TTS_SECOND_CHUNK_TOKENS = 32;
constexpr uint32_t TTS_CHUNK_TOKENS = 48;
// Customer cap: no chunk may carry more than 1.0 s of audio (audio quality).
// At 20 ms/token that is 50. This is the validation ceiling -- it must NOT be
// TTS_CHUNK_TOKENS itself, or the steady size could only ever be lowered.
constexpr uint32_t TTS_CHUNK_TOKENS_MAX = 50;

// Audio withheld per chunk as a playback cushion, and the safety headroom
// subtracted from the first playback deadline. The deadlines below are derived
// from these, so the two cannot silently disagree.
constexpr uint32_t TTS_MS_PER_TOKEN = 20;
constexpr uint32_t TTS_FIRST_CHUNK_WITHHELD_MS = 120;
constexpr uint32_t TTS_CHUNK_WITHHELD_MS = 240;
constexpr uint32_t TTS_HEADROOM_MS = 40;

// Latency targets. FC is measured from request arrival; the rest are
// inter-chunk arrival deadlines. Derived by default:
//   SC   = first chunk returned - headroom = 340 - 120 - 40 = 180
//   TC   = second chunk returned           = 640 - 240      = 400
//   TC4+ = steady chunk returned           = 960 - 240      = 720
// Each is env-overridable; override only to explore, since a value that
// disagrees with the chunk sizes describes a contract the client is not using.
constexpr uint32_t TTS_FC_P50_MS = 100;
constexpr uint32_t TTS_FC_P99_MS = 125;
constexpr uint32_t TTS_SC_P99_MS =
    TTS_FIRST_CHUNK_TOKENS * TTS_MS_PER_TOKEN - TTS_FIRST_CHUNK_WITHHELD_MS - TTS_HEADROOM_MS;
constexpr uint32_t TTS_TC_P99_MS =
    TTS_SECOND_CHUNK_TOKENS * TTS_MS_PER_TOKEN - TTS_CHUNK_WITHHELD_MS;
constexpr uint32_t TTS_TC4_P99_MS =
    TTS_CHUNK_TOKENS * TTS_MS_PER_TOKEN - TTS_CHUNK_WITHHELD_MS;
static_assert(TTS_SC_P99_MS == 180 && TTS_TC_P99_MS == 400 && TTS_TC4_P99_MS == 720,
              "derived TTS deadlines must match the agreed 180/400/720 contract");
constexpr uint32_t TTS_VOICE_SAMPLE_RATE_HZ = 16000;
constexpr uint16_t TTS_VOICE_CHANNELS = 1;
constexpr uint32_t TTS_AUDIO_SAMPLE_RATE_HZ = 48000;
constexpr uint16_t TTS_AUDIO_CHANNELS = 1;
// When false, the TTS scheduler is built without a socket-backed voice
// encoder: no encoder H2D/D2H connection is attempted at startup, so the
// server can run against a speechlm+decoder-only deployment. Voice-sample
// (reference audio) requests then fail fast instead of hanging. Default true
// preserves the full three-pipeline behaviour.
constexpr bool TTS_ENCODER_ENABLED = true;

// Hard cap on speech tokens generated per request. 0 keeps the engine's own
// TtsSchedulerParams default (3000, roughly a minute of audio). Blaze samples
// on device with top_k clamped to 32 and no repetition/frequency penalties, so
// long prompts can degenerate into a repeated token and never emit
// <|speech_end|>; this bounds that runaway to a predictable truncation.
constexpr uint32_t TTS_MAX_NEW_TOKENS = 0;

// A second limit on speech tokens that follows the text: a request may
// generate at most TTS_MAX_NEW_TOKENS_TEXT_BASE plus this many percent of the
// speech tokens its text is estimated to need (see
// utils/tts_length_limit.hpp), and never more than TTS_MAX_NEW_TOKENS. With a
// split text (TTS_SPLIT_CHARS) it applies to each piece. A request that
// misses end of speech otherwise runs to the fixed cap however short its
// text is. 0 = off. Below 100 the limit would be under the estimate itself
// and cut ordinary speech, so start-up refuses 1 to 99.
constexpr uint32_t TTS_MAX_NEW_TOKENS_TEXT_PERCENT = 0;
constexpr uint32_t TTS_MAX_NEW_TOKENS_TEXT_PERCENT_MIN = 100;
constexpr uint32_t TTS_MAX_NEW_TOKENS_TEXT_BASE = 150;

// Texts longer than this many characters are cut at sentence ends into pieces
// of at most this length, spoken one after another on the same stream (see
// utils/tts_text_split.hpp). The TTS model drops words in long texts and can
// stop before their end; pieces of a few hundred characters avoid both.
// 0 = off: every text goes to the model whole.
constexpr size_t TTS_SPLIT_CHARS = 0;
// The smallest limit accepted when the split is on. Every piece is a request
// of its own, with its own prompt, and a piece shorter than a short sentence
// is cut in the middle of a clause more often than at its end: a limit of a
// few characters would make hundreds of requests of a word or less from one
// text. Start-up refuses a smaller value instead of running like that.
constexpr size_t TTS_SPLIT_CHARS_MIN = 20;

// Speech sampling sent to blaze per request. Anything is better than leaving
// it unset: the engine's default-constructed SamplingParams (1.0 / -1 / 1.0)
// is untruncated sampling over the 65536-entry FSQ codebook, whose long
// low-probability tail degrades the audio and keeps the model from converging
// on <|speech_end|>.
//
// top_k: tt-blaze multi_token_new up to d771a3886 clamped it to [1, 32] on
// device (softmax_top_p kernel). From 1721755859 (llama rebase, tt-metal
// v0.83.0-dev20261105) the SpeechLM samples from a 64-wide top-K chain
// (inworld_tts2_speechlm LM_HEAD_MAX_TOP_K = 64), so 64 is both the default
// and the ceiling. Against an older blaze the device silently clamps it back
// to 32; set TTS_TOP_K=32 there to keep the log honest.
//
// Temperature 1.0 leaves the distribution unsharpened within those top_k
// candidates, trading more prosodic variation for more tail draws; the
// reference standalone driver sharpens to 0.6 instead. Both have been run on
// these weights. Set TTS_TEMPERATURE to compare without a rebuild.
constexpr float TTS_TEMPERATURE = 1.0F;
constexpr float TTS_TOP_P = 0.9F;
constexpr uint32_t TTS_TOP_K = 64;
// The widest device-side top_k (new blaze), mirrored here so an out-of-range
// value is rejected at config-parse time with the env var's name rather than
// silently clamped on device.
constexpr uint32_t TTS_TOP_K_MAX = 64;
// Repetition penalty (divisive) and frequency penalty (subtractive) over the
// codes already generated, applied on device by blaze 1721755859 and later
// (words 48-63 of the batch-8 wire). Defaults are the model's reference
// sampling (temperature 1.0, top_p 0.9, repetition 1.1, frequency 0.1;
// presence 0.0, which the wire has no field for). An older blaze ignores these
// words, so there they are sent but have no effect. 1.0 / 0.0 turns them off.
constexpr float TTS_REPETITION_PENALTY = 1.1F;
constexpr float TTS_FREQUENCY_PENALTY = 0.1F;

// Leading BOS for the TTS prompt. The reference compiler emits
//   [BOS, <|bot|>, ...text..., <|speech_start|>]
// but compilePromptString() starts at <|bot|> and Tokenizer::encode() does not
// add special tokens, so the prompt was one token short of what the model was
// trained on. Empty string = auto-detect bos_token from the
// tokenizer_config.json sitting next to TTS_TOKENIZER_PATH; set TTS_BOS_TOKEN
// to override the literal, or TTS_ADD_BOS_TOKEN=0 to restore the old no-BOS
// behaviour.
constexpr const char* TTS_BOS_TOKEN = "";
constexpr bool TTS_ADD_BOS_TOKEN = true;

// Transport for the TTS encoder / decoder pipelines: "socket" (tt-metal H2D/D2H
// shared memory, descriptors under /dev/shm) or "tcp" (reach a remote
// socket_encoder.py / socket_decoder.py through a tts_socket_proxy).
//
// TCP exists because tt-metal's H2D/D2H sockets are shared-memory only: when
// blaze occupies every chip of the quad host there is no local chip left for
// the codecs, so they run on another host behind a proxy that owns the shm hop
// there. The speechlm pipeline is shm-only and is unaffected by these.
// Default "socket" preserves the existing single-host behaviour.
constexpr const char* TTS_ENCODER_TRANSPORT = "socket";
constexpr const char* TTS_DECODER_TRANSPORT = "socket";

// tts_socket_proxy endpoints, used only when the matching transport is "tcp".
// Host has no default on purpose — an unset host with transport=tcp is a
// configuration error and is rejected at startup rather than dialled blindly.
// The port matches tt_llm_engine::pipeline::tts_proxy::kDefaultPort.
constexpr const char* TTS_ENCODER_PROXY_HOST = "";
constexpr const char* TTS_DECODER_PROXY_HOST = "";
constexpr uint16_t TTS_PROXY_PORT = 5610;

constexpr const char* TTS_ENCODER_SOCKET_DESCRIPTOR_PREFIX = "tts2_encoder";
constexpr const char* TTS_SPEECHLM_SOCKET_DESCRIPTOR_PREFIX = "tts2_speechlm";
constexpr const char* TTS_DECODER_SOCKET_DESCRIPTOR_PREFIX = "tts2_decoder";

}  // namespace tt::config::defaults
