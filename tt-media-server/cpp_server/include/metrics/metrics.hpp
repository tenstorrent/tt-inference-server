// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <prometheus/counter.h>
#include <prometheus/family.h>
#include <prometheus/gauge.h>
#include <prometheus/histogram.h>
#include <prometheus/registry.h>
#include <prometheus/summary.h>

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <string>
#include <thread>
#include <unordered_map>
#include <variant>

#include "metrics/tts_conditioning_stage.hpp"

namespace tt::metrics {

/**
 * Singleton Prometheus metrics registry for the TT inference server.
 *
 * All metric observations are handled by a dedicated background thread.
 * Callers (LLM service threads) only push lightweight event structs onto a
 * bounded queue — one atomic push per token, zero prometheus work on the
 * critical path.  If the queue is full, the event is dropped and a warning
 * is logged.
 *
 * setQueueDepth() is the exception: it writes a Gauge directly (called
 * twice per request, not per token — negligible overhead).
 *
 * Expose metrics via GET /metrics → renderText().
 */
class ServerMetrics {
 public:
  static ServerMetrics& instance();

  ServerMetrics(const ServerMetrics&) = delete;
  ServerMetrics& operator=(const ServerMetrics&) = delete;
  ~ServerMetrics();

  /**
   * Called when a streaming request is submitted to the service.
   * Starts the per-request timer and stores the prompt token count.
   */
  void onRequestSubmitted(uint32_t task_id, int prompt_tokens);

  /** Called for every generated token. Captures a timestamp on the caller's
   *  thread and pushes a lightweight event; the background thread derives
   *  TTFT, ITL, and token counts from the event stream. */
  void onToken(uint32_t task_id);

  /**
   * Called when a request produces its final token.
   * Records e2e latency, generation token count, and success counter.
   * Cleans up per-request state.
   */
  void onRequestCompleted(uint32_t task_id, const std::string& finish_reason);

  /**
   * Update the in-flight request gauge (call after pending_tasks_ changes).
   * Tracks all requests from submission through final token delivery.
   * Called directly (not via queue) — twice per request, not per token.
   */
  void setQueueDepth(double n);

  /**
   * Update the active sessions gauge.
   * Called directly from SessionManager when sessions are created or removed.
   */
  void setActiveSessionsCount(double n);

  /**
   * Set the number of committed KV-cache blocks occupied by a slot.
   *
   * This is the *logical* prefix-cache block count tracked by SessionManager
   * (1 key block + remaining blocks), counting only full/committed blocks and
   * refreshed when a session's prefix is registered at turn end. It is not the
   * memory-manager's physical occupancy.
   *
   * Called directly (session-lifecycle frequency, not per token). `slotId` is
   * a bounded label (slot pool size); never label by session UUID.
   */
  void setSlotBlocks(uint32_t slotId, double blocks);

  /**
   * Remove a slot's block gauge. MUST be called when a slot is deallocated
   * (session closed/evicted) so Prometheus stops reporting a stale value.
   */
  void removeSlot(uint32_t slotId);

  /**
   * Record one completed HTTP request/response pair. Called from the Drogon
   * pre-sending advice hook. `status_code` is the numeric HTTP status
   * (200, 4xx, 5xx).
   *
   * Writes directly to the counter; Prometheus counters are internally
   * thread-safe, and HTTP response rate is orders of magnitude lower than
   * token rate, so no queueing is necessary.
   */
  void onHttpResponse(const std::string& method, int statusCode);

  /**
   * Record one prefix-cache lookup on a per-token basis. Called once per
   * request that enters the hash-based prefix cache routing path, on every
   * worker role (prefill, decode, or aggregated).
   *
   * `promptTokens` is the request's full (block-aligned) prompt length and
   * increments the queries denominator; `matchedTokens` is how many of
   * those tokens were already cached and reused, incrementing the hits
   * numerator (0 on a miss). Hit rate is then
   * `rate(hits) / rate(queries)` — a continuous per-token measure rather
   * than the old whole-prompt hit/miss.
   *
   * Writes directly to the counters (two Increments per request, not per
   * token), so queueing would be unnecessary overhead.
   */
  void onPrefixCacheLookup(uint32_t promptTokens, uint32_t matchedTokens);

  /**
   * Record how long one conditioning stage took for a TTS request. Called once
   * per stage that actually ran, at most four times per request.
   *
   * Stages that did not run are not observed at all, rather than observed as
   * zero: a `voice_encode` sample of 0 would otherwise be indistinguishable
   * from a cache hit and would drag every quantile for that stage toward zero.
   *
   * Writes the Summary directly rather than via the event queue — this is
   * per-request, not per-token, frequency, and prometheus-cpp Summary::Observe
   * takes its own mutex, so calling from Drogon request threads and from the
   * TTS audio-drain threads is safe.
   */
  void onTtsConditioning(TtsConditioningStage stage, double seconds);

  /**
   * Record a finished TTS request's total time, from service entry (before any
   * conditioning) through delivery of its terminal event. Conditioning is
   * measured inside this interval, which is what lets it be read as a share of
   * engine time rather than an unrelated number.
   * Same direct-write rationale as onTtsConditioning().
   */
  void onTtsRequestDuration(double seconds);

  /**
   * Video service telemetry (one set of series per server, no model label).
   * All are per-task / per-sweep frequency, so they write directly.
   *
   * Phases of `onVideoOverhead`: the server-side cost around the device run,
   * i.e. what a request pays on top of the generation itself.
   */
  enum class VideoOverheadPhase : size_t {
    RequestWrite = 0,  // request-<id>.json written to the payload dir
    ShmEnqueue,        // push into the shm task queue
    ResponseHandling,  // response json read + callback + cleanup
    Count
  };
  /** Task taken by a worker; `queueWaitSeconds` = submit -> claim. */
  void onVideoTaskClaimed(double queueWaitSeconds);
  /** Task result arrived. `generationSeconds` is the worker's own measurement,
   *  `e2eSeconds` runs from submit to the result being popped. */
  void onVideoTaskDone(bool ok, double generationSeconds, double e2eSeconds);
  void onVideoOverhead(VideoOverheadPhase phase, double seconds);
  /**
   * Denoising and VAE decode time of one finished video, as the model runner
   * measured them (see VideoStageTimings). One histogram sample per stage that
   * was timed, labelled with the device group and the output resolution
   * ("WxH" or "unknown"), as the Python server's video stage metrics.
   */
  void onVideoStages(const std::string& device, const std::string& resolution,
                     std::optional<double> denoiseSeconds,
                     std::optional<double> vaeSeconds);
  /** Jobs currently in the store, by status (queued, in_progress, ...). */
  void setVideoJobs(const std::array<size_t, 6>& byStatus);
  void onVideoSweep(size_t evicted, size_t stuck);

  /**
   * Canary monitor (services/canary_monitor.hpp). The same series as the
   * Python server (telemetry_client.py): tt_canary_state{model_type,state},
   * tt_canary_failures_total{model_type,depth},
   * tt_canary_probe_latency_seconds{model_type,depth} and
   * tt_canary_last_success_timestamp{model_type}. `depth` is "shallow" or
   * "deep". They only export what the monitor saw; nothing reads them back.
   */
  void setCanaryState(const std::string& modelType, const std::string& state,
                      const std::vector<std::string>& allStates);
  void onCanaryMiss(const std::string& modelType, const std::string& depth);
  void onCanarySuccess(const std::string& modelType, const std::string& depth,
                       double latencySeconds);
  /** result: "ok", "failed" or "gave_up". */

  /** Render the full registry in Prometheus text exposition format. */
  std::string renderText() const;

 private:
  ServerMetrics();

  // -------------------------------------------------------------------------
  // Event types pushed onto the queue by LLM service threads.
  // Timestamps are captured at call time so measurements are accurate
  // even though processing happens asynchronously.
  // -------------------------------------------------------------------------
  struct EventRequestSubmitted {
    uint32_t task_id;
    std::chrono::steady_clock::time_point time;
    int prompt_tokens;
  };
  struct EventToken {
    uint32_t task_id;
    std::chrono::steady_clock::time_point time;
  };
  struct EventRequestCompleted {
    uint32_t task_id;
    std::chrono::steady_clock::time_point time;
    std::string finish_reason;
  };

  using MetricsEvent =
      std::variant<EventRequestSubmitted, EventToken, EventRequestCompleted>;

  // -------------------------------------------------------------------------
  // Background thread
  // -------------------------------------------------------------------------
  static constexpr size_t kMaxEventQueueSize = 65536;

  bool tryPushEvent(MetricsEvent event);
  void metricsLoop();
  void processEvent(const MetricsEvent& event);
  void handleRequestSubmitted(const EventRequestSubmitted& e);
  void handleToken(const EventToken& e);
  void handleRequestCompleted(const EventRequestCompleted& e);

  std::queue<MetricsEvent> event_queue_;
  std::mutex event_queue_mutex_;
  std::condition_variable event_queue_cv_;
  std::atomic<bool> running_{false};
  std::thread metrics_thread_;

  // -------------------------------------------------------------------------
  // Per-request timing state — only accessed from metrics_thread_.
  // No mutex needed: single consumer.
  // -------------------------------------------------------------------------
  struct RequestContext {
    std::chrono::steady_clock::time_point start_time;
    std::chrono::steady_clock::time_point first_token_time;
    std::chrono::steady_clock::time_point prev_token_time;
    int prompt_tokens = 0;
    int generation_tokens = 0;
  };
  std::unordered_map<uint32_t, RequestContext> contexts_;

  // -------------------------------------------------------------------------
  // Prometheus objects — only written from metrics_thread_,
  // read by renderText() (prometheus internal locks handle that safely).
  // -------------------------------------------------------------------------
  std::string model_name_;
  std::shared_ptr<prometheus::Registry> registry_;

  // --- counters ---
  prometheus::Counter* prompt_tokens_total_{nullptr};
  prometheus::Counter* generation_tokens_total_{nullptr};
  prometheus::Family<prometheus::Counter>* request_success_family_{nullptr};
  std::unordered_map<std::string, prometheus::Counter*>
      request_success_by_reason_;
  prometheus::Family<prometheus::Counter>* http_requests_family_{nullptr};
  prometheus::Counter* prefix_cache_queries_total_{nullptr};
  prometheus::Counter* prefix_cache_hits_total_{nullptr};

  // --- gauges ---
  prometheus::Gauge* queue_depth_{nullptr};
  prometheus::Gauge* max_queue_size_{nullptr};
  prometheus::Gauge* decoding_requests_{nullptr};
  prometheus::Gauge* active_sessions_{nullptr};
  prometheus::Family<prometheus::Gauge>* slot_blocks_family_{nullptr};

  std::mutex slot_blocks_mutex_;

  // --- latency summaries (exact quantiles via CKMS, 60 s sliding window) ---
  prometheus::Summary* e2e_latency_seconds_{nullptr};
  prometheus::Summary* ttft_seconds_{nullptr};
  prometheus::Summary* inter_token_latency_seconds_{nullptr};
  prometheus::Summary* tpot_seconds_{nullptr};

  // --- token-count histograms ---
  prometheus::Histogram* request_prompt_tokens_{nullptr};
  prometheus::Histogram* request_generation_tokens_{nullptr};

  // --- TTS conditioning summaries (one per stage, plus the denominator) ---
  // The family itself is not kept: every stage series is pre-created in the
  // constructor, so nothing on the request path ever has to Add() a label set.
  std::array<prometheus::Summary*, TTS_CONDITIONING_STAGE_COUNT>
      tts_conditioning_{};
  prometheus::Summary* tts_request_duration_seconds_{nullptr};

  // --- video service ---------------------------------------------------------
  prometheus::Histogram* video_queue_wait_seconds_{nullptr};
  prometheus::Histogram* video_generation_seconds_{nullptr};
  prometheus::Histogram* video_e2e_ok_seconds_{nullptr};
  prometheus::Histogram* video_e2e_error_seconds_{nullptr};
  prometheus::Counter* video_tasks_ok_{nullptr};
  prometheus::Counter* video_tasks_error_{nullptr};
  std::array<prometheus::Histogram*,
             static_cast<size_t>(VideoOverheadPhase::Count)>
      video_overhead_{};
  std::array<prometheus::Gauge*, 6> video_jobs_{};
  prometheus::Family<prometheus::Histogram>* video_denoise_seconds_{nullptr};
  prometheus::Family<prometheus::Histogram>* video_vae_decode_seconds_{nullptr};
  prometheus::Counter* video_sweep_evicted_{nullptr};
  prometheus::Counter* video_sweep_stuck_{nullptr};
  // --- canary monitor --------------------------------------------------------
  prometheus::Family<prometheus::Gauge>* canaryStateFamily{nullptr};
  prometheus::Family<prometheus::Counter>* canaryFailuresFamily{nullptr};
  prometheus::Family<prometheus::Histogram>* canaryLatencyFamily{nullptr};
  prometheus::Family<prometheus::Gauge>* canaryLastSuccessFamily{nullptr};
};

}  // namespace tt::metrics
