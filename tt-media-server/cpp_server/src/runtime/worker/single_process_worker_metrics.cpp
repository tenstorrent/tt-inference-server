// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

#include "runtime/worker/single_process_worker_metrics.hpp"

#include <unistd.h>

#include <cstdint>

#include "config/settings.hpp"
#include "runtime/worker/blaze_metrics_layout.hpp"
#include "runtime/worker/tts_metrics_layout.hpp"
#include "runtime/worker/worker_metrics_clock.hpp"
#include "runtime/worker/worker_metrics_shm.hpp"
#include "utils/logger.hpp"

namespace tt::worker {

SingleProcessWorkerMetrics& SingleProcessWorkerMetrics::instance() {
  static SingleProcessWorkerMetrics inst;
  return inst;
}

void SingleProcessWorkerMetrics::initialize(int workerId,
                                            MetricsLayout layout) {
  workerId_ = workerId;
  layout_ = layout;

  const std::string shmName = tt::config::workerMetricsShmName();
  shm_ = WorkerMetricsShm::open(shmName);
  if (shm_ == nullptr) {
    TT_LOG_CRITICAL(
        "[SingleProcessWorkerMetrics] Worker {} failed to attach to shm '{}'; "
        "metrics disabled",
        workerId, shmName);
    return;
  }

  size_t numSlots = shm_->numWorkers();
  if (workerId < 0 || static_cast<size_t>(workerId) >= numSlots) {
    TT_LOG_CRITICAL(
        "[SingleProcessWorkerMetrics] Worker id {} out of range "
        "(num_workers={}); metrics disabled",
        workerId, numSlots);
    shm_.reset();
    return;
  }

  shm_->bumpGeneration(workerId);
  shm_->setLayout(workerId, layout);
  shm_->setPid(workerId, static_cast<int32_t>(getpid()));

  // Seed heartbeat timestamps so age starts at ~0 instead of since-epoch.
  const size_t stepIdx = stepEpochIdx();
  const size_t outputIdx = outputEpochIdx();
  if (stepIdx != SIZE_MAX) {
    auto now = nowMs();
    shm_->storeScratch(workerId, stepIdx, now);
    shm_->storeScratch(workerId, outputIdx, now);
  }
  if (layout == MetricsLayout::BLAZE_RUNNER) {
    shm_->storeScratch(workerId, sp_pipeline::SCRATCH_ACTIVE_REQUESTS, 0);
  }
  if (layout == MetricsLayout::TTS_RUNNER) {
    // Same reason as the heartbeats above: the vocode clock is its own cell,
    // so it needs its own seed or last-vocode age reads as decades.
    shm_->storeScratch(workerId, tts::SCRATCH_LAST_VOCODE_EPOCH_MS, nowMs());
  }

  TT_LOG_INFO(
      "[SingleProcessWorkerMetrics] Worker {} attached to shm '{}' slot {}, "
      "layout={}",
      workerId, shmName, workerId, static_cast<uint32_t>(layout));
}

uint64_t SingleProcessWorkerMetrics::nowMs() {
  // Same clock the renderers read these stamps back with.
  return tt::worker::nowMs();
}

size_t SingleProcessWorkerMetrics::stepEpochIdx() const {
  switch (layout_) {
    case MetricsLayout::BLAZE_RUNNER:
      return sp_pipeline::SCRATCH_STEP_EPOCH_MS;
    case MetricsLayout::TTS_RUNNER:
      return tts::SCRATCH_STEP_EPOCH_MS;
    default:
      return SIZE_MAX;
  }
}

size_t SingleProcessWorkerMetrics::outputEpochIdx() const {
  switch (layout_) {
    case MetricsLayout::BLAZE_RUNNER:
      return sp_pipeline::SCRATCH_LAST_OUTPUT_EPOCH_MS;
    case MetricsLayout::TTS_RUNNER:
      return tts::SCRATCH_LAST_OUTPUT_EPOCH_MS;
    default:
      return SIZE_MAX;
  }
}

void SingleProcessWorkerMetrics::updateStepHeartbeat() {
  if (shm_ == nullptr) return;
  const size_t idx = stepEpochIdx();
  if (idx == SIZE_MAX) return;
  shm_->storeScratch(workerId_, idx, nowMs());
}

void SingleProcessWorkerMetrics::updateOutputHeartbeat() {
  if (shm_ == nullptr) return;
  const size_t idx = outputEpochIdx();
  if (idx == SIZE_MAX) return;
  shm_->storeScratch(workerId_, idx, nowMs());
}

void SingleProcessWorkerMetrics::onCodecToken(tts::VoiceSource source) {
  if (shm_ == nullptr || layout_ != MetricsLayout::TTS_RUNNER) return;
  shm_->fetchAddScratch(workerId_, tts::codecTokensIdx(source), 1);
  shm_->storeScratch(workerId_, tts::SCRATCH_LAST_OUTPUT_EPOCH_MS, nowMs());
}

void SingleProcessWorkerMetrics::onVocodedAudio(tts::BatchBucket bucket,
                                                uint64_t frames,
                                                uint64_t chunks) {
  if (shm_ == nullptr || layout_ != MetricsLayout::TTS_RUNNER) return;
  shm_->fetchAddScratch(workerId_, tts::audioFramesIdx(bucket), frames);
  shm_->fetchAddScratch(workerId_, tts::vocoderChunksIdx(bucket), chunks);
  shm_->storeScratch(workerId_, tts::SCRATCH_LAST_VOCODE_EPOCH_MS, nowMs());
}

void SingleProcessWorkerMetrics::publishAudioSampleRate(uint32_t sampleRateHz) {
  if (shm_ == nullptr || layout_ != MetricsLayout::TTS_RUNNER) return;
  shm_->storeScratch(workerId_, tts::SCRATCH_AUDIO_SAMPLE_RATE_HZ,
                     static_cast<uint64_t>(sampleRateHz));
}

void SingleProcessWorkerMetrics::publishSchedulerStats(
    const tts::SchedulerStats& stats) {
  if (shm_ == nullptr || layout_ != MetricsLayout::TTS_RUNNER) return;
  for (size_t i = 0; i < stats.size(); ++i) {
    shm_->storeScratch(
        workerId_, tts::schedulerStatIdx(static_cast<tts::SchedulerStat>(i)),
        stats[i]);
  }
  shm_->storeScratch(workerId_, tts::SCRATCH_SCHEDULER_STATS_EPOCH_MS, nowMs());
}

void SingleProcessWorkerMetrics::incrementActiveRequests() {
  if (shm_ == nullptr) return;
  uint64_t prev =
      shm_->fetchAddScratch(workerId_, sp_pipeline::SCRATCH_ACTIVE_REQUESTS, 1);
  if (prev == 0) {
    shm_->storeScratch(workerId_, sp_pipeline::SCRATCH_LAST_OUTPUT_EPOCH_MS,
                       nowMs());
  }
}

void SingleProcessWorkerMetrics::decrementActiveRequests() {
  if (shm_ == nullptr) return;
  shm_->fetchSubScratch(workerId_, sp_pipeline::SCRATCH_ACTIVE_REQUESTS, 1);
}

void SingleProcessWorkerMetrics::incrementSpPipelineEvent(
    SpPipelineEvent event) {
  if (shm_ == nullptr) return;
  size_t idx = 0;
  switch (event) {
    case SpPipelineEvent::IDLE_TO_RUNNING:
      idx = sp_pipeline::SCRATCH_EV_IDLE_TO_RUNNING;
      break;
    case SpPipelineEvent::RUNNING_TO_STOP_ACK:
      idx = sp_pipeline::SCRATCH_EV_RUNNING_TO_STOP_ACK;
      break;
    case SpPipelineEvent::DEFERRED_EVICT_REPLAYED:
      idx = sp_pipeline::SCRATCH_EV_DEFERRED_EVICT_REPLAYED;
      break;
    case SpPipelineEvent::DEFERRED_SUBMIT_LATCHED:
      idx = sp_pipeline::SCRATCH_EV_DEFERRED_SUBMIT_LATCHED;
      break;
    case SpPipelineEvent::DEFERRED_SUBMIT_REPLAYED:
      idx = sp_pipeline::SCRATCH_EV_DEFERRED_SUBMIT_REPLAYED;
      break;
    case SpPipelineEvent::DEFERRED_SUBMIT_SUPERSEDED:
      idx = sp_pipeline::SCRATCH_EV_DEFERRED_SUBMIT_SUPERSEDED;
      break;
    case SpPipelineEvent::DEFERRED_EVICT_LATCHED:
      idx = sp_pipeline::SCRATCH_EV_DEFERRED_EVICT_LATCHED;
      break;
  }
  shm_->fetchAddScratch(workerId_, idx, 1);
}

void SingleProcessWorkerMetrics::scratchStoreU64(size_t idx, uint64_t value) {
  if (shm_ == nullptr || idx >= WORKER_SCRATCH_U64_COUNT) return;
  shm_->storeScratch(workerId_, idx, value);
}

void SingleProcessWorkerMetrics::scratchAddU64(size_t idx, uint64_t delta) {
  if (shm_ == nullptr || idx >= WORKER_SCRATCH_U64_COUNT) return;
  shm_->fetchAddScratch(workerId_, idx, delta);
}

void SingleProcessWorkerMetrics::onTurnStart(uint32_t slotId,
                                             uint32_t inputTokens) {
  if (shm_ == nullptr) return;
  if (slotId >= sp_pipeline::MAX_LLM_SLOTS) return;
  const uint64_t now = nowMs();
  shm_->storeScratch(
      workerId_,
      sp_pipeline::llmSlotIdx(slotId, sp_pipeline::LLM_FIELD_LAST_INPUT_TOKENS),
      inputTokens);
  shm_->storeScratch(workerId_,
                     sp_pipeline::llmSlotIdx(
                         slotId, sp_pipeline::LLM_FIELD_CURRENT_OUTPUT_TOKENS),
                     0);
  shm_->storeScratch(workerId_,
                     sp_pipeline::llmSlotIdx(
                         slotId, sp_pipeline::LLM_FIELD_TURN_START_EPOCH_MS),
                     now);
  shm_->storeScratch(workerId_,
                     sp_pipeline::llmSlotIdx(
                         slotId, sp_pipeline::LLM_FIELD_FIRST_TOKEN_EPOCH_MS),
                     0);
  shm_->fetchAddScratch(workerId_, sp_pipeline::SCRATCH_TOTAL_PROMPT_TOKENS,
                        inputTokens);
}

void SingleProcessWorkerMetrics::onOutputToken(uint32_t slotId) {
  if (shm_ == nullptr) return;
  if (slotId >= sp_pipeline::MAX_LLM_SLOTS) return;
  const size_t curIdx = sp_pipeline::llmSlotIdx(
      slotId, sp_pipeline::LLM_FIELD_CURRENT_OUTPUT_TOKENS);
  const uint64_t prev = shm_->fetchAddScratch(workerId_, curIdx, 1);
  if (prev == 0) {
    shm_->storeScratch(workerId_,
                       sp_pipeline::llmSlotIdx(
                           slotId, sp_pipeline::LLM_FIELD_FIRST_TOKEN_EPOCH_MS),
                       nowMs());
  }
  shm_->fetchAddScratch(workerId_, sp_pipeline::SCRATCH_TOTAL_GENERATION_TOKENS,
                        1);
}

void SingleProcessWorkerMetrics::onTurnComplete(uint32_t slotId,
                                                uint32_t accepts,
                                                uint32_t rejects) {
  if (shm_ == nullptr) return;
  if (slotId >= sp_pipeline::MAX_LLM_SLOTS) return;
  const uint64_t now = nowMs();
  const uint64_t osl = shm_->loadScratch(
      workerId_, sp_pipeline::llmSlotIdx(
                     slotId, sp_pipeline::LLM_FIELD_CURRENT_OUTPUT_TOKENS));
  const uint64_t firstTokenMs = shm_->loadScratch(
      workerId_, sp_pipeline::llmSlotIdx(
                     slotId, sp_pipeline::LLM_FIELD_FIRST_TOKEN_EPOCH_MS));

  // TPOT excludes prefill: numerator is (now - first_token_ms) and
  // denominator is (osl - 1). Skip the gauge update if we don't have at
  // least two decode tokens — the previous turn's value remains visible.
  if (osl >= 2 && firstTokenMs > 0 && now > firstTokenMs) {
    const uint64_t decodeMs = now - firstTokenMs;
    const uint64_t tpotUs = (decodeMs * 1000ULL) / (osl - 1);
    shm_->storeScratch(
        workerId_,
        sp_pipeline::llmSlotIdx(slotId, sp_pipeline::LLM_FIELD_LAST_TPOT_US),
        tpotUs);
  }

  // Acceptance rate as basis points so it stays a single u64 cell.
  // 10000 bps = 100.00 %. If neither path fired, leave the previous value.
  const uint32_t total = accepts + rejects;
  if (total > 0) {
    const uint64_t bps = (static_cast<uint64_t>(accepts) * 10000ULL) / total;
    shm_->storeScratch(
        workerId_,
        sp_pipeline::llmSlotIdx(
            slotId, sp_pipeline::LLM_FIELD_LAST_ACCEPTANCE_RATE_BPS),
        bps);
  }

  shm_->storeScratch(workerId_,
                     sp_pipeline::llmSlotIdx(
                         slotId, sp_pipeline::LLM_FIELD_LAST_OUTPUT_TOKENS),
                     osl);
  shm_->fetchAddScratch(workerId_, sp_pipeline::SCRATCH_TOTAL_SPEC_ACCEPTS,
                        accepts);
  shm_->fetchAddScratch(workerId_, sp_pipeline::SCRATCH_TOTAL_SPEC_REJECTS,
                        rejects);
}

}  // namespace tt::worker
