// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

#include "runtime/worker/tts_worker_metrics_renderer.hpp"

#include <array>
#include <string>

#include "config/settings.hpp"
#include "runtime/worker/tts_metrics_layout.hpp"
#include "runtime/worker/worker_metrics_clock.hpp"

namespace tt::worker {
namespace {

using Stat = tts::SchedulerStat;

struct SchedulerSeries {
  Stat stat;
  const char* name;
  const char* help;
  double divisor;  // of the shm value: 1e6 turns microseconds into seconds
};

constexpr double US = 1e6;

// Gauges first, then cumulative counters (exported as gauges, like the
// _total series above). Unless the engine runs with TTS_STATS=1 only the
// queue sizes, underruns, misses and stall time move.
constexpr std::array<SchedulerSeries, tts::SCHEDULER_STAT_COUNT>
    SCHEDULER_SERIES{{
        {Stat::LiveStreams, "tt_tts_scheduler_live_streams",
         "Streams whose first chunk was admitted and that have not finished",
         1.0},
        {Stat::RealtimeLimitMilli, "tt_tts_scheduler_realtime_limit_streams",
         "Realtime admission limit on live streams, 0 when it is off", 1e3},
        {Stat::MeanPerCodeUs, "tt_tts_scheduler_per_code_seconds",
         "Mean measured wall time per audio code of the live streams", US},
        {Stat::DecoderEstUs, "tt_tts_scheduler_decoder_estimate_seconds",
         "Estimated time from shipping a chunk's codes to its audio", US},
        {Stat::PrefillQueue, "tt_tts_scheduler_prefill_queue",
         "Requests waiting for prefill", 1.0},
        {Stat::FirstChunkWaiting, "tt_tts_scheduler_first_chunk_waiting",
         "Prefilled requests waiting for admission", 1.0},
        {Stat::FirstChunkReady, "tt_tts_scheduler_first_chunk_ready",
         "Admitted first chunks waiting for a free slot", 1.0},
        {Stat::ActiveChunks, "tt_tts_scheduler_active_chunks",
         "Chunks being generated", 1.0},
        {Stat::PagesInFlight, "tt_tts_scheduler_pages_in_flight",
         "SpeechLM pages sent and not yet read back", 1.0},
        {Stat::DecoderQueue, "tt_tts_scheduler_decoder_queue",
         "Code chunks waiting for the audio decoder", 1.0},
        {Stat::PrefillPages, "tt_tts_scheduler_prefill_pages_total",
         "SpeechLM prefill pages sent", 1.0},
        {Stat::DecodePages, "tt_tts_scheduler_decode_pages_total",
         "SpeechLM decode pages sent", 1.0},
        {Stat::DecodePageRows, "tt_tts_scheduler_decode_page_rows_total",
         "Live rows carried by decode pages; divided by decode pages it is "
         "the page occupancy",
         1.0},
        {Stat::FirstChunksAdmitted,
         "tt_tts_scheduler_first_chunks_admitted_total",
         "First chunks admitted", 1.0},
        {Stat::GateWaitUs, "tt_tts_scheduler_gate_wait_seconds_total",
         "Time first chunks waited from prefill done to admission", US},
        {Stat::SlotWaitUs, "tt_tts_scheduler_slot_wait_seconds_total",
         "Time admitted first chunks waited for a free slot", US},
        {Stat::PrefillsDone, "tt_tts_scheduler_prefills_total",
         "Requests whose prefill finished", 1.0},
        {Stat::PrefillUs, "tt_tts_scheduler_prefill_seconds_total",
         "Time from submit to prefill done, queueing included", US},
        {Stat::FirstChunksSlotted,
         "tt_tts_scheduler_first_chunks_slotted_total",
         "First chunks that got a slot after the realtime admission wait", 1.0},
        {Stat::GateClosedMaxLiveUs,
         "tt_tts_scheduler_gate_closed_max_live_seconds_total",
         "Time admission stayed closed on the live-stream cap while a request "
         "waited",
         US},
        {Stat::GateClosedUnmeasuredUs,
         "tt_tts_scheduler_gate_closed_unmeasured_seconds_total",
         "Time admission stayed closed for lack of a per-code measurement "
         "while a request waited",
         US},
        {Stat::GateClosedRealtimeUs,
         "tt_tts_scheduler_gate_closed_realtime_seconds_total",
         "Time admission stayed closed on the realtime limit while a request "
         "waited",
         US},
        {Stat::DecoderChunks, "tt_tts_scheduler_decoder_chunks_total",
         "Chunks back from the audio decoder", 1.0},
        {Stat::DecoderUs, "tt_tts_scheduler_decoder_seconds_total",
         "Time from shipping a chunk's codes to its audio being ready", US},
        {Stat::FirstAudios, "tt_tts_scheduler_first_audios_total",
         "Requests whose first audio was ready", 1.0},
        {Stat::FirstAudioUs, "tt_tts_scheduler_first_audio_seconds_total",
         "Time from submit to first audio", US},
        {Stat::PacingUnderruns, "tt_tts_scheduler_pacing_underruns_total",
         "Times the scheduler skipped a stream's sleep between chunks "
         "because it was too slow to stay ahead of playback",
         1.0},
        {Stat::RealtimeMisses, "tt_tts_scheduler_realtime_misses_total",
         "Chunks whose audio was ready after the listener had played "
         "everything sent before it (decoder output, network not included)",
         1.0},
        {Stat::StallUs, "tt_tts_scheduler_stall_seconds_total",
         "Silence those late chunks caused", US},
    }};

constexpr bool seriesInStatOrder() {
  for (size_t i = 0; i < SCHEDULER_SERIES.size(); ++i) {
    if (static_cast<size_t>(SCHEDULER_SERIES[i].stat) != i) return false;
  }
  return true;
}
static_assert(seriesInStatOrder(),
              "SCHEDULER_SERIES must list every SchedulerStat in order");

}  // namespace

void TtsWorkerMetricsRenderer::prebuildGauges(prometheus::Registry& registry,
                                              int workerId) {
  registry_ = &registry;
  if (alive_family_ == nullptr) {
    alive_family_ = &prometheus::BuildGauge()
                         .Name("tt_worker_alive")
                         .Help("1 while the worker process is running")
                         .Register(registry);
    step_age_family_ = &prometheus::BuildGauge()
                            .Name("tt_worker_heartbeat_age_seconds")
                            .Help("Seconds since the worker last called step()")
                            .Register(registry);
    output_age_family_ =
        &prometheus::BuildGauge()
             .Name("tt_worker_last_output_age_seconds")
             .Help("Seconds since the worker last emitted a codec token")
             .Register(registry);
    codec_tokens_family_ =
        &prometheus::BuildGauge()
             .Name("tt_tts_codec_tokens_total")
             .Help(
                 "Cumulative acoustic/codec tokens emitted by the TTS decoder "
                 "on this worker since it last (re)started. Codec-token "
                 "throughput is rate(tt_tts_codec_tokens_total[...]) — the "
                 "autoregressive decode capacity that has to stay ahead of "
                 "playback. Labelled by worker_id, its DEVICE_IDS group "
                 "(device), model_name, and how the voice was specified "
                 "(voice_source).")
             .Register(registry);
    audio_frames_family_ =
        &prometheus::BuildGauge()
             .Name("tt_tts_audio_frames_total")
             .Help(
                 "Cumulative PCM frames (samples per channel) the vocoder "
                 "reconstructed from acoustic tokens on this worker since it "
                 "last (re)started. Samples/s is "
                 "rate(tt_tts_audio_frames_total[...]); audio seconds per "
                 "wall second (the real-time factor, <1.0 means "
                 "reconstruction cannot keep up with playback) is that rate "
                 "divided by tt_tts_audio_sample_rate_hz. Read against "
                 "tt_tts_codec_tokens_total it separates a waveform-"
                 "reconstruction bottleneck from a token-generation one. "
                 "Counts what the vocoder produced, including chunks a full "
                 "audio queue then rejected. Labelled by worker_id, its "
                 "DEVICE_IDS group (device), model_name, and the bucketed "
                 "vocode batch size (batch).")
             .Register(registry);
    vocoder_chunks_family_ =
        &prometheus::BuildGauge()
             .Name("tt_tts_vocoder_chunks_total")
             .Help(
                 "Cumulative audio chunks the vocoder emitted, bucketed like "
                 "tt_tts_audio_frames_total. Dividing frames by chunks gives "
                 "mean frames per chunk, which tells apart 'fewer chunks' "
                 "from 'shorter chunks' when audio throughput drops.")
             .Register(registry);
    sample_rate_family_ =
        &prometheus::BuildGauge()
             .Name("tt_tts_audio_sample_rate_hz")
             .Help(
                 "Output sample rate this worker emits (TTS_AUDIO_SAMPLE_RATE"
                 "_HZ). Divisor that converts tt_tts_audio_frames_total into "
                 "audio seconds.")
             .Register(registry);
    vocode_age_family_ =
        &prometheus::BuildGauge()
             .Name("tt_tts_last_vocode_age_seconds")
             .Help(
                 "Seconds since the worker last emitted a vocoded audio "
                 "chunk. Its own clock, separate from "
                 "tt_worker_last_output_age_seconds (last codec token): this "
                 "one ageing while that one does not is the vocoder stalling "
                 "behind a healthy decoder.")
             .Register(registry);
  }

  const std::string idStr = std::to_string(workerId);
  // DEVICE_IDS group for this worker, e.g. "0,1,2,3" — its TT_VISIBLE_DEVICES
  // value, which is the per-device identity of the worker process.
  const std::string device =
      tt::config::visibleDevicesForWorker(static_cast<size_t>(workerId));
  const std::string modelName = tt::config::runnerType();

  WorkerGauges g;
  g.alive = &alive_family_->Add({{"worker_id", idStr}});
  g.step_age = &step_age_family_->Add({{"worker_id", idStr}});
  g.output_age = &output_age_family_->Add({{"worker_id", idStr}});
  g.vocode_age = &vocode_age_family_->Add({{"worker_id", idStr}});
  g.sample_rate = &sample_rate_family_->Add({{"worker_id", idStr}});
  for (size_t i = 0; i < tts::VOICE_SOURCE_COUNT; ++i) {
    g.codec_tokens[i] = &codec_tokens_family_->Add(
        {{"worker_id", idStr},
         {"device", device},
         {"model_name", modelName},
         {"voice_source",
          tts::voiceSourceLabel(static_cast<tts::VoiceSource>(i))}});
  }
  for (size_t i = 0; i < tts::BATCH_BUCKET_COUNT; ++i) {
    const prometheus::Labels labels{
        {"worker_id", idStr},
        {"device", device},
        {"model_name", modelName},
        {"batch", tts::batchBucketLabel(static_cast<tts::BatchBucket>(i))}};
    g.audio_frames[i] = &audio_frames_family_->Add(labels);
    g.vocoder_chunks[i] = &vocoder_chunks_family_->Add(labels);
  }
  gauges_[workerId] = g;
}

void TtsWorkerMetricsRenderer::render(const WorkerMetricsShm& shm, int workerId,
                                      bool isAlive) {
  auto it = gauges_.find(workerId);
  if (it == gauges_.end()) return;
  WorkerGauges& g = it->second;

  const size_t slot = static_cast<size_t>(workerId);
  const uint64_t now = nowMs();
  const uint64_t stepMs = shm.loadScratch(slot, tts::SCRATCH_STEP_EPOCH_MS);
  const uint64_t outputMs =
      shm.loadScratch(slot, tts::SCRATCH_LAST_OUTPUT_EPOCH_MS);
  const uint64_t vocodeMs =
      shm.loadScratch(slot, tts::SCRATCH_LAST_VOCODE_EPOCH_MS);

  g.alive->Set(isAlive ? 1.0 : 0.0);
  g.step_age->Set(ageSeconds(stepMs, now));
  g.output_age->Set(ageSeconds(outputMs, now));
  g.vocode_age->Set(ageSeconds(vocodeMs, now));
  g.sample_rate->Set(static_cast<double>(
      shm.loadScratch(slot, tts::SCRATCH_AUDIO_SAMPLE_RATE_HZ)));

  for (size_t i = 0; i < tts::VOICE_SOURCE_COUNT; ++i) {
    const uint64_t tokens = shm.loadScratch(
        slot, tts::codecTokensIdx(static_cast<tts::VoiceSource>(i)));
    g.codec_tokens[i]->Set(static_cast<double>(tokens));
  }

  for (size_t i = 0; i < tts::BATCH_BUCKET_COUNT; ++i) {
    const auto bucket = static_cast<tts::BatchBucket>(i);
    g.audio_frames[i]->Set(static_cast<double>(
        shm.loadScratch(slot, tts::audioFramesIdx(bucket))));
    g.vocoder_chunks[i]->Set(static_cast<double>(
        shm.loadScratch(slot, tts::vocoderChunksIdx(bucket))));
  }

  renderSchedulerStats(shm, workerId, g);
}

void TtsWorkerMetricsRenderer::renderSchedulerStats(const WorkerMetricsShm& shm,
                                                    int workerId,
                                                    WorkerGauges& g) {
  const size_t slot = static_cast<size_t>(workerId);
  if (shm.loadScratch(slot, tts::SCRATCH_SCHEDULER_STATS_EPOCH_MS) == 0) {
    return;
  }
  if (g.scheduler[0] == nullptr) {
    if (registry_ == nullptr) return;
    for (size_t i = 0; i < SCHEDULER_SERIES.size(); ++i) {
      if (scheduler_families_[i] == nullptr) {
        scheduler_families_[i] = &prometheus::BuildGauge()
                                      .Name(SCHEDULER_SERIES[i].name)
                                      .Help(SCHEDULER_SERIES[i].help)
                                      .Register(*registry_);
      }
      g.scheduler[i] = &scheduler_families_[i]->Add(
          {{"worker_id", std::to_string(workerId)}});
    }
  }
  for (size_t i = 0; i < SCHEDULER_SERIES.size(); ++i) {
    const uint64_t value = shm.loadScratch(
        slot, tts::schedulerStatIdx(static_cast<tts::SchedulerStat>(i)));
    g.scheduler[i]->Set(static_cast<double>(value) /
                        SCHEDULER_SERIES[i].divisor);
  }
}

}  // namespace tt::worker
