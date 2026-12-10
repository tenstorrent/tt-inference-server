// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "metrics/metrics.hpp"

#include <prometheus/text_serializer.h>

#include <array>
#include <sstream>

#include "config/settings.hpp"
#include "utils/logger.hpp"

namespace tt::metrics {

ServerMetrics& ServerMetrics::instance() {
  static ServerMetrics inst;
  return inst;
}

// Quantiles reported by the latency summaries (φ, ε) — exact values, 60 s
// window.
static const prometheus::Summary::Quantiles K_LATENCY_QUANTILES{
    {0.50, 0.01},
    {0.90, 0.005},
    {0.95, 0.005},
    {0.99, 0.001},
};

static const prometheus::Histogram::BucketBoundaries K_PROMPT_TOKEN_BUCKETS{
    1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4096, 8192};

static const prometheus::Histogram::BucketBoundaries K_GEN_TOKEN_BUCKETS{
    1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 4096};

static const std::array<std::string, 5> K_PRECREATED_FINISH_REASONS = {
    "stop", "length", "tool_calls", "abort", "error"};

const char* ttsConditioningStageLabel(TtsConditioningStage stage) {
  switch (stage) {
    case TtsConditioningStage::TextConditioning:
      return "text_conditioning";
    case TtsConditioningStage::VoiceNormalization:
      return "voice_normalization";
    case TtsConditioningStage::VoiceEncode:
      return "voice_encode";
    case TtsConditioningStage::PromptCompile:
      return "prompt_compile";
  }
  return "unknown";
}

ServerMetrics::ServerMetrics() {
  model_name_ = tt::config::runnerType();
  registry_ = std::make_shared<prometheus::Registry>();

  const std::map<std::string, std::string> modelLabel = {
      {"model_name", model_name_}};

  // ----- counters --------------------------------------------------------
  prompt_tokens_total_ = &prometheus::BuildCounter()
                              .Name("tt_prompt_tokens_total")
                              .Help("Total number of prompt tokens processed")
                              .Register(*registry_)
                              .Add(modelLabel);

  generation_tokens_total_ =
      &prometheus::BuildCounter()
           .Name("tt_generation_tokens_total")
           .Help("Total number of generation tokens produced")
           .Register(*registry_)
           .Add(modelLabel);

  request_success_family_ =
      &prometheus::BuildCounter()
           .Name("tt_request_success_total")
           .Help("Number of completed requests labelled by finish reason")
           .Register(*registry_);
  for (const auto& reason : K_PRECREATED_FINISH_REASONS) {
    request_success_by_reason_.emplace(
        reason, &request_success_family_->Add({{"model_name", model_name_},
                                               {"finished_reason", reason}}));
  }

  http_requests_family_ =
      &prometheus::BuildCounter()
           .Name("tt_http_requests_total")
           .Help(
               "HTTP requests served by the Drogon app, labelled by method "
               "and response status code. 2xx/3xx are successes; 4xx/5xx "
               "are failures.")
           .Register(*registry_);

  prefix_cache_queries_total_ =
      &prometheus::BuildCounter()
           .Name("tt_prefix_cache_queries_total")
           .Help(
               "Total prompt tokens that entered the prefix-cache lookup "
               "path (block-aligned), across every request. Denominator for "
               "the per-token prefix cache hit rate (matches vLLM's "
               "vllm:prefix_cache_queries_total): "
               "rate(tt_prefix_cache_hits_total[5m]) / "
               "rate(tt_prefix_cache_queries_total[5m]).")
           .Register(*registry_)
           .Add(modelLabel);

  prefix_cache_hits_total_ =
      &prometheus::BuildCounter()
           .Name("tt_prefix_cache_hits_total")
           .Help(
               "Total prompt tokens served from an existing session's KV "
               "cache (the reused prefix), across every request. Numerator "
               "for the per-token prefix cache hit rate (matches vLLM's "
               "vllm:prefix_cache_hits_total).")
           .Register(*registry_)
           .Add(modelLabel);

  // ----- gauges ----------------------------------------------------------
  queue_depth_ =
      &prometheus::BuildGauge()
           .Name("tt_num_requests_in_flight")
           .Help(
               "Number of requests in flight: from submission to final token "
               "delivery (includes queued, prefilling, and decoding)")
           .Register(*registry_)
           .Add({});

  max_queue_size_ = &prometheus::BuildGauge()
                         .Name("tt_max_queue_size")
                         .Help(
                             "Configured maximum number of requests that can "
                             "be queued (MAX_QUEUE_SIZE)")
                         .Register(*registry_)
                         .Add({});
  max_queue_size_->Set(static_cast<double>(tt::config::maxQueueSize()));

  decoding_requests_ =
      &prometheus::BuildGauge()
           .Name("tt_num_decoding_requests")
           .Help(
               "Number of requests actively generating tokens (excludes "
               "queued and prefilling requests)")
           .Register(*registry_)
           .Add({});

  active_sessions_ =
      &prometheus::BuildGauge()
           .Name("tt_num_active_sessions")
           .Help("Number of active sessions currently managed by the server")
           .Register(*registry_)
           .Add({});

  slot_blocks_family_ =
      &prometheus::BuildGauge()
           .Name("tt_slot_blocks")
           .Help(
               "Number of committed KV-cache blocks occupied by each slot "
               "(logical prefix-cache view: 1 key block + remaining blocks, "
               "full blocks only). Refreshed when a session's prefix is "
               "registered at turn end. Labelled by slot_id (bounded by the "
               "slot pool size).")
           .Register(*registry_);

  // ----- latency summaries (exact quantiles, 60 s sliding window) ----------
  e2e_latency_seconds_ =
      &prometheus::BuildSummary()
           .Name("tt_e2e_request_latency_seconds")
           .Help("End-to-end request latency from submission to final token")
           .Register(*registry_)
           .Add(modelLabel, K_LATENCY_QUANTILES, std::chrono::seconds{60}, 5);

  ttft_seconds_ =
      &prometheus::BuildSummary()
           .Name("tt_time_to_first_token_seconds")
           .Help("Time from request submission to first generated token")
           .Register(*registry_)
           .Add(modelLabel, K_LATENCY_QUANTILES, std::chrono::seconds{60}, 5);

  inter_token_latency_seconds_ =
      &prometheus::BuildSummary()
           .Name("tt_inter_token_latency_seconds")
           .Help("Latency between consecutive generated tokens (decode step)")
           .Register(*registry_)
           .Add(modelLabel, K_LATENCY_QUANTILES, std::chrono::seconds{60}, 5);

  tpot_seconds_ =
      &prometheus::BuildSummary()
           .Name("tt_time_per_output_token_seconds")
           .Help(
               "Per-request time per output token, averaged over the decode "
               "phase: (last_token_time - first_token_time) / "
               "(generation_tokens - 1). Excludes prefill/TTFT. Only observed "
               "for requests that produced at least two generation tokens.")
           .Register(*registry_)
           .Add(modelLabel, K_LATENCY_QUANTILES, std::chrono::seconds{60}, 5);

  request_prompt_tokens_ =
      &prometheus::BuildHistogram()
           .Name("tt_request_prompt_tokens")
           .Help("Distribution of prompt token counts per request")
           .Register(*registry_)
           .Add(modelLabel, K_PROMPT_TOKEN_BUCKETS);

  request_generation_tokens_ =
      &prometheus::BuildHistogram()
           .Name("tt_request_generation_tokens")
           .Help("Distribution of generated token counts per request")
           .Register(*registry_)
           .Add(modelLabel, K_GEN_TOKEN_BUCKETS);

  // ----- TTS conditioning (preprocessing vs synthesis) ---------------------
  // Pre-created per stage so a stage that has not run yet still exposes a
  // series, and so no label map is built on the request path.
  auto* conditioningFamily =
      &prometheus::BuildSummary()
           .Name("tt_tts_conditioning_seconds")
           .Help(
               "Time spent preparing a TTS request rather than synthesizing "
               "it: building the conditioning from text or from a voice "
               "sample. Labelled by stage (text_conditioning, "
               "voice_normalization, voice_encode, prompt_compile); the two "
               "paths are disjoint, and text_conditioning covers the whole "
               "text-only path including its prompt compilation, so it never "
               "runs alongside prompt_compile. Short utterances can be "
               "dominated by this rather than by audio generation; its share "
               "of engine time is sum(rate(tt_tts_conditioning_seconds_sum)) / "
               "sum(rate(tt_tts_request_duration_seconds_sum)) — both sides "
               "aggregated, since the stage label would otherwise stop the two "
               "series from pairing at all. Only stages that "
               "actually ran are observed, so voice_encode is silent on a "
               "voice-sample cache hit rather than reporting zero.")
           .Register(*registry_);
  for (size_t i = 0; i < TTS_CONDITIONING_STAGE_COUNT; ++i) {
    auto stageLabels = modelLabel;
    stageLabels.emplace("stage", ttsConditioningStageLabel(
                                     static_cast<TtsConditioningStage>(i)));
    tts_conditioning_[i] = &conditioningFamily->Add(
        stageLabels, K_LATENCY_QUANTILES, std::chrono::seconds{60}, 5);
  }

  tts_request_duration_seconds_ =
      &prometheus::BuildSummary()
           .Name("tt_tts_request_duration_seconds")
           .Help(
               "Total time for a finished TTS request, from service entry "
               "(before any conditioning) through delivery of its terminal "
               "event. Conditioning is measured inside this interval, so it is "
               "the denominator for conditioning's share of engine time. Only "
               "requests the engine ran to a terminal event are observed.")
           .Register(*registry_)
           .Add(modelLabel, K_LATENCY_QUANTILES, std::chrono::seconds{60}, 5);

  // ----- video service ----------------------------------------------------
  // A video runs tens of seconds to minutes, so the default buckets (which
  // stop at 10 s) would put everything into +Inf.
  static const prometheus::Histogram::BucketBoundaries kVideoSeconds{
      0.1, 0.5, 1,   2,   5,   10,  20,   30,  45,
      60,  90,  120, 180, 300, 600, 1200, 1800};
  // Server-side overhead is in microseconds to milliseconds.
  static const prometheus::Histogram::BucketBoundaries kOverheadSeconds{
      0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.0025, 0.005,
      0.01,    0.025,  0.05,    0.1,    0.5,   1};
  video_queue_wait_seconds_ =
      &prometheus::BuildHistogram()
           .Name("tt_video_queue_wait_seconds")
           .Help("Time a video task waited from submit until a worker took it")
           .Register(*registry_)
           .Add({}, kVideoSeconds);
  video_denoise_seconds_ =
      &prometheus::BuildHistogram()
           .Name("tt_video_denoise_seconds")
           .Help(
               "Time of the whole denoising loop of one video, by device "
               "group and output resolution")
           .Register(*registry_);
  video_vae_decode_seconds_ =
      &prometheus::BuildHistogram()
           .Name("tt_video_vae_decode_seconds")
           .Help(
               "Time of the latent-to-pixel VAE decode of one video, by "
               "device group and output resolution")
           .Register(*registry_);
  video_generation_seconds_ =
      &prometheus::BuildHistogram()
           .Name("tt_video_generation_seconds")
           .Help("Worker-side time of one video task (as the worker measured)")
           .Register(*registry_)
           .Add({}, kVideoSeconds);
  auto* videoE2e =
      &prometheus::BuildHistogram()
           .Name("tt_video_e2e_seconds")
           .Help(
               "Video task time from submit until its result reached the "
               "server, by outcome")
           .Register(*registry_);
  video_e2e_ok_seconds_ = &videoE2e->Add({{"outcome", "ok"}}, kVideoSeconds);
  video_e2e_error_seconds_ =
      &videoE2e->Add({{"outcome", "error"}}, kVideoSeconds);
  auto* videoTasks = &prometheus::BuildCounter()
                          .Name("tt_video_tasks_total")
                          .Help("Finished video tasks by outcome")
                          .Register(*registry_);
  video_tasks_ok_ = &videoTasks->Add({{"outcome", "ok"}});
  video_tasks_error_ = &videoTasks->Add({{"outcome", "error"}});
  auto* videoOverhead =
      &prometheus::BuildHistogram()
           .Name("tt_video_server_overhead_seconds")
           .Help(
               "Server-side cost around the device run, by phase "
               "(request_write, shm_enqueue, response_handling)")
           .Register(*registry_);
  static const char* kOverheadPhases[] = {"request_write", "shm_enqueue",
                                          "response_handling"};
  for (size_t i = 0; i < video_overhead_.size(); ++i) {
    video_overhead_[i] =
        &videoOverhead->Add({{"phase", kOverheadPhases[i]}}, kOverheadSeconds);
  }
  auto* videoJobs = &prometheus::BuildGauge()
                         .Name("tt_video_jobs")
                         .Help("Video jobs in the store, by status")
                         .Register(*registry_);
  static const char* kJobStatuses[] = {"queued", "in_progress", "completed",
                                       "failed", "cancelled",   "cancelling"};
  for (size_t i = 0; i < video_jobs_.size(); ++i) {
    video_jobs_[i] = &videoJobs->Add({{"status", kJobStatuses[i]}});
  }
  auto* videoSweep = &prometheus::BuildCounter()
                          .Name("tt_video_job_cleanup_total")
                          .Help(
                              "Jobs removed or failed by the background "
                              "cleaner (evicted = expired, stuck = stale_job)")
                          .Register(*registry_);
  video_sweep_evicted_ = &videoSweep->Add({{"kind", "evicted"}});
  video_sweep_stuck_ = &videoSweep->Add({{"kind", "stuck"}});

  // ----- canary monitor ---------------------------------------------------
  canaryStateFamily =
      &prometheus::BuildGauge()
           .Name("tt_canary_state")
           .Help(
               "Current canary-monitor state (1 for the active state, 0 "
               "otherwise)")
           .Register(*registry_);
  canaryFailuresFamily =
      &prometheus::BuildCounter()
           .Name("tt_canary_failures_total")
           .Help(
               "Total number of canary-monitor probe misses (timeout / "
               "error / falsy)")
           .Register(*registry_);
  canaryLatencyFamily =
      &prometheus::BuildHistogram()
           .Name("tt_canary_probe_latency_seconds")
           .Help("Round-trip latency of a canary-monitor probe in seconds")
           .Register(*registry_);
  canaryLastSuccessFamily =
      &prometheus::BuildGauge()
           .Name("tt_canary_last_success_timestamp")
           .Help("Unix timestamp of the last successful canary-monitor probe")
           .Register(*registry_);

  // ----- start background metrics thread ----------------------------------
  running_ = true;
  metrics_thread_ = std::thread(&ServerMetrics::metricsLoop, this);
}

ServerMetrics::~ServerMetrics() {
  {
    std::lock_guard<std::mutex> lock(event_queue_mutex_);
    running_ = false;
  }
  event_queue_cv_.notify_all();
  if (metrics_thread_.joinable()) metrics_thread_.join();
}

// -----------------------------------------------------------------------------
// Public API — capture timestamp immediately, push event, return.
// Zero prometheus work on the calling thread.
// -----------------------------------------------------------------------------

void ServerMetrics::onRequestSubmitted(uint32_t taskId, int promptTokens) {
  if (!tryPushEvent(EventRequestSubmitted{
          taskId, std::chrono::steady_clock::now(), promptTokens})) {
    TT_LOG_WARN("[ServerMetrics] event queue full, dropping RequestSubmitted");
  }
}

void ServerMetrics::onToken(uint32_t taskId) {
  if (!tryPushEvent(EventToken{taskId, std::chrono::steady_clock::now()})) {
    TT_LOG_WARN("[ServerMetrics] event queue full, dropping Token");
  }
}

void ServerMetrics::onRequestCompleted(uint32_t taskId,
                                       const std::string& finishReason) {
  if (!tryPushEvent(EventRequestCompleted{
          taskId, std::chrono::steady_clock::now(), finishReason})) {
    TT_LOG_WARN("[ServerMetrics] event queue full, dropping RequestCompleted");
  }
}

void ServerMetrics::setQueueDepth(double n) {
  // Called twice per request (not per token) — write directly.
  queue_depth_->Set(n);
}

void ServerMetrics::setActiveSessionsCount(double n) {
  // Called when sessions are created/removed — write directly.
  active_sessions_->Set(n);
}

void ServerMetrics::setSlotBlocks(uint32_t slotId, double blocks) {
  // Called at turn-end prefix registration — session-lifecycle frequency.
  // Family::Add is idempotent for identical labels, so this reuses the
  // existing gauge for the slot.
  std::lock_guard<std::mutex> lock(slot_blocks_mutex_);
  slot_blocks_family_
      ->Add({{"model_name", model_name_}, {"slot_id", std::to_string(slotId)}})
      .Set(blocks);
}

void ServerMetrics::removeSlot(uint32_t slotId) {
  // Drop the series so Prometheus stops reporting a stale value after the
  // slot is deallocated. Add() returns the existing gauge (or creates one),
  // which Remove() then deletes from the family. Locked against setSlotBlocks
  // (see above): Remove() destroys the Gauge that a concurrent Add().Set()
  // could still be writing.
  std::lock_guard<std::mutex> lock(slot_blocks_mutex_);
  auto& gauge = slot_blocks_family_->Add(
      {{"model_name", model_name_}, {"slot_id", std::to_string(slotId)}});
  slot_blocks_family_->Remove(&gauge);
}

void ServerMetrics::onHttpResponse(const std::string& method, int statusCode) {
  http_requests_family_
      ->Add({{"model_name", model_name_},
             {"method", method},
             {"status_code", std::to_string(statusCode)}})
      .Increment();
}

void ServerMetrics::onPrefixCacheLookup(uint32_t promptTokens,
                                        uint32_t matchedTokens) {
  if (promptTokens > 0) prefix_cache_queries_total_->Increment(promptTokens);
  if (matchedTokens > 0) prefix_cache_hits_total_->Increment(matchedTokens);
}

void ServerMetrics::onTtsConditioning(TtsConditioningStage stage,
                                      double seconds) {
  const auto index = static_cast<size_t>(stage);
  if (index >= tts_conditioning_.size() ||
      tts_conditioning_[index] == nullptr) {
    return;
  }
  tts_conditioning_[index]->Observe(seconds);
}

void ServerMetrics::onTtsRequestDuration(double seconds) {
  if (tts_request_duration_seconds_ == nullptr) return;
  tts_request_duration_seconds_->Observe(seconds);
}

void ServerMetrics::onVideoTaskClaimed(double queueWaitSeconds) {
  if (video_queue_wait_seconds_ != nullptr) {
    video_queue_wait_seconds_->Observe(queueWaitSeconds);
  }
}

void ServerMetrics::onVideoTaskDone(bool ok, double generationSeconds,
                                    double e2eSeconds) {
  if (video_tasks_ok_ == nullptr) return;
  (ok ? video_tasks_ok_ : video_tasks_error_)->Increment();
  (ok ? video_e2e_ok_seconds_ : video_e2e_error_seconds_)->Observe(e2eSeconds);
  // A failed task has no generation time worth a sample.
  if (ok && generationSeconds > 0) {
    video_generation_seconds_->Observe(generationSeconds);
  }
}

void ServerMetrics::onVideoStages(const std::string& device,
                                  const std::string& resolution,
                                  std::optional<double> denoiseSeconds,
                                  std::optional<double> vaeSeconds) {
  // The same bucket edges as the Python server's stage histograms, so the two
  // can be read side by side. A decode takes seconds, the sampling loop tens of
  // seconds to minutes.
  static const prometheus::Histogram::BucketBoundaries kDenoiseSeconds{
      1, 2, 5, 10, 20, 30, 45, 60, 90, 120, 180, 240, 300, 420, 600, 900, 1200};
  static const prometheus::Histogram::BucketBoundaries kVaeSeconds{
      0.25, 0.5, 1,  2,  3,  5,  7.5, 10,  12.5, 15, 20,
      25,   30,  40, 50, 60, 90, 120, 180, 300,  600};
  const prometheus::Labels labels{{"device_id", device},
                                  {"resolution", resolution}};
  if (denoiseSeconds && video_denoise_seconds_ != nullptr) {
    video_denoise_seconds_->Add(labels, kDenoiseSeconds)
        .Observe(*denoiseSeconds);
  }
  if (vaeSeconds && video_vae_decode_seconds_ != nullptr) {
    video_vae_decode_seconds_->Add(labels, kVaeSeconds).Observe(*vaeSeconds);
  }
}

void ServerMetrics::onVideoOverhead(VideoOverheadPhase phase, double seconds) {
  const auto index = static_cast<size_t>(phase);
  if (index < video_overhead_.size() && video_overhead_[index] != nullptr) {
    video_overhead_[index]->Observe(seconds);
  }
}

void ServerMetrics::setVideoJobs(const std::array<size_t, 6>& byStatus) {
  for (size_t i = 0; i < byStatus.size(); ++i) {
    if (video_jobs_[i] != nullptr) {
      video_jobs_[i]->Set(static_cast<double>(byStatus[i]));
    }
  }
}

void ServerMetrics::onVideoSweep(size_t evicted, size_t stuck) {
  if (video_sweep_evicted_ == nullptr) return;
  if (evicted != 0)
    video_sweep_evicted_->Increment(static_cast<double>(evicted));
  if (stuck != 0) video_sweep_stuck_->Increment(static_cast<double>(stuck));
}

void ServerMetrics::setCanaryState(const std::string& modelType,
                                   const std::string& state,
                                   const std::vector<std::string>& allStates) {
  if (canaryStateFamily == nullptr) return;
  for (const auto& candidate : allStates) {
    canaryStateFamily->Add({{"model_type", modelType}, {"state", candidate}})
        .Set(candidate == state ? 1.0 : 0.0);
  }
}

void ServerMetrics::onCanaryMiss(const std::string& modelType,
                                 const std::string& depth) {
  if (canaryFailuresFamily == nullptr) return;
  canaryFailuresFamily->Add({{"model_type", modelType}, {"depth", depth}})
      .Increment();
}

namespace {
// The Python histogram uses the prometheus_client default buckets.
const prometheus::Histogram::BucketBoundaries K_DEFAULT_BUCKETS{
    0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25,
    0.5,   0.75, 1.0,   2.5,  5.0,   7.5, 10.0};
}  // namespace

void ServerMetrics::onCanarySuccess(const std::string& modelType,
                                    const std::string& depth,
                                    double latencySeconds) {
  if (canaryLastSuccessFamily == nullptr) return;
  canaryLastSuccessFamily->Add({{"model_type", modelType}})
      .Set(std::chrono::duration<double>(
               std::chrono::system_clock::now().time_since_epoch())
               .count());
  canaryLatencyFamily
      ->Add({{"model_type", modelType}, {"depth", depth}}, K_DEFAULT_BUCKETS)
      .Observe(latencySeconds);
}

// -----------------------------------------------------------------------------
// Queue helpers
// -----------------------------------------------------------------------------

bool ServerMetrics::tryPushEvent(MetricsEvent event) {
  std::lock_guard<std::mutex> lock(event_queue_mutex_);
  if (event_queue_.size() >= kMaxEventQueueSize) {
    return false;
  }
  const bool wasEmpty = event_queue_.empty();
  event_queue_.push(std::move(event));
  // Only wake the consumer when the queue transitions empty → non-empty.
  // Notifying on every push causes a futex syscall per token (~120k/s on the
  // mock runner), which is the dominant source of overhead.
  if (wasEmpty) event_queue_cv_.notify_one();
  return true;
}

// -----------------------------------------------------------------------------
// Background thread — sole consumer of the queue and contexts_ map.
// No locking needed for contexts_ or prometheus objects here.
// -----------------------------------------------------------------------------

void ServerMetrics::metricsLoop() {
  while (true) {
    std::queue<MetricsEvent> batch;
    {
      std::unique_lock<std::mutex> lock(event_queue_mutex_);
      event_queue_cv_.wait(
          lock, [this] { return !event_queue_.empty() || !running_.load(); });
      if (event_queue_.empty()) break;  // running_ == false and queue drained
      // Swap the entire queue out under the lock, then release immediately.
      // Producers can keep pushing while we process the batch.
      std::swap(batch, event_queue_);
    }
    while (!batch.empty()) {
      processEvent(batch.front());
      batch.pop();
    }
  }
}

void ServerMetrics::processEvent(const MetricsEvent& event) {
  std::visit(
      [this](const auto& e) {
        using T = std::decay_t<decltype(e)>;
        if constexpr (std::is_same_v<T, EventRequestSubmitted>)
          handleRequestSubmitted(e);
        else if constexpr (std::is_same_v<T, EventToken>)
          handleToken(e);
        else if constexpr (std::is_same_v<T, EventRequestCompleted>)
          handleRequestCompleted(e);
      },
      event);
}

void ServerMetrics::handleRequestSubmitted(const EventRequestSubmitted& e) {
  contexts_.emplace(e.task_id, RequestContext{.start_time = e.time,
                                              .first_token_time = {},
                                              .prev_token_time = {},
                                              .prompt_tokens = e.prompt_tokens,
                                              .generation_tokens = 0});
}

void ServerMetrics::handleToken(const EventToken& e) {
  auto it = contexts_.find(e.task_id);
  if (it == contexts_.end()) return;
  auto& ctx = it->second;

  if (ctx.generation_tokens == 0) {
    double ttft =
        std::chrono::duration<double>(e.time - ctx.start_time).count();
    ttft_seconds_->Observe(ttft);
    decoding_requests_->Increment();
    ctx.first_token_time = e.time;
  } else {
    double itl =
        std::chrono::duration<double>(e.time - ctx.prev_token_time).count();
    inter_token_latency_seconds_->Observe(itl);
  }
  ctx.prev_token_time = e.time;
  ctx.generation_tokens++;
}

void ServerMetrics::handleRequestCompleted(const EventRequestCompleted& e) {
  auto it = contexts_.find(e.task_id);
  if (it == contexts_.end()) return;
  const RequestContext ctx = it->second;
  contexts_.erase(it);

  e2e_latency_seconds_->Observe(
      std::chrono::duration<double>(e.time - ctx.start_time).count());

  if (ctx.generation_tokens >= 2) {
    double tpot = std::chrono::duration<double>(ctx.prev_token_time -
                                                ctx.first_token_time)
                      .count() /
                  static_cast<double>(ctx.generation_tokens - 1);
    tpot_seconds_->Observe(tpot);
  }

  if (ctx.generation_tokens > 0) decoding_requests_->Decrement();

  if (ctx.prompt_tokens > 0) {
    prompt_tokens_total_->Increment(ctx.prompt_tokens);
    request_prompt_tokens_->Observe(static_cast<double>(ctx.prompt_tokens));
  }
  if (ctx.generation_tokens > 0)
    generation_tokens_total_->Increment(ctx.generation_tokens);
  request_generation_tokens_->Observe(
      static_cast<double>(ctx.generation_tokens));

  auto reasonIt = request_success_by_reason_.find(e.finish_reason);
  if (reasonIt == request_success_by_reason_.end()) {
    auto* counter = &request_success_family_->Add(
        {{"model_name", model_name_}, {"finished_reason", e.finish_reason}});
    reasonIt =
        request_success_by_reason_.emplace(e.finish_reason, counter).first;
  }
  reasonIt->second->Increment();
}

// -----------------------------------------------------------------------------
// Scrape endpoint — prometheus internal locks make this safe to call from
// any thread while the metrics thread calls Observe()/Increment().
// -----------------------------------------------------------------------------

std::string ServerMetrics::renderText() const {
  prometheus::TextSerializer serializer;
  std::ostringstream ss;
  serializer.Serialize(ss, registry_->Collect());
  return ss.str();
}

}  // namespace tt::metrics
