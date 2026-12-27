// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "services/tts_service.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include "services/tts_admission.hpp"
#include "utils/id_generator.hpp"
#include "utils/logger.hpp"
#include "utils/tts_delivery_lag.hpp"
#include "utils/tts_text_split.hpp"
#include "utils/tts_traffic_log.hpp"

namespace tt::services {

namespace {

// Outcome label for a traffic record. Kept here rather than on the enum: it is
// a wire string that analysis scripts match on, so it should change only when
// someone means to change the capture format.
const char* finishReasonName(domain::tts::TtsFinishReason reason) {
  switch (reason) {
    case domain::tts::TtsFinishReason::Completed:
      return "completed";
    case domain::tts::TtsFinishReason::Cancelled:
      return "cancelled";
    case domain::tts::TtsFinishReason::Error:
    case domain::tts::TtsFinishReason::NoAudio:  // ended as Error, see below
      return "error";
  }
  return "unknown";
}

// How long an audio thread waits for a message before it retries what is
// held. Short against the time a listener would notice between two pieces
// of a text, long against the cost of a wake-up per idle thread.
constexpr std::chrono::milliseconds kHeldRetryPeriod{20};

}  // namespace

TtsService::TtsService(config::TtsConfig config,
                       std::unique_ptr<tt::worker::WorkerManager> workerManager,
                       std::unique_ptr<tt::ipc::tts::TtsQueueSet> queueManager)
    : ttsConfig(std::move(config)),
      workerManager(std::move(workerManager)),
      queueManager(std::move(queueManager)),
      requestPreprocessor(ttsConfig) {
  if (!this->workerManager) {
    throw std::invalid_argument("TtsService: workerManager must not be null");
  }
  if (!this->queueManager || !this->queueManager->taskQueue) {
    throw std::invalid_argument("TtsService: queueManager must not be null");
  }
  TT_LOG_INFO(
      "[TtsService] Initialized worker-backed TTS service "
      "(runner={}, capacity={} = min(TTS_TASK_QUEUE_CAPACITY={}, "
      "TTS_MAX_USERS={}), output_rate={}Hz, channels={}, workers={})",
      runnerInUse(), capacityLimit(), ttsConfig.taskQueueCapacity,
      ttsConfig.maxUsers, ttsConfig.audioSampleRateHz, ttsConfig.audioChannels,
      this->queueManager->audioQueues.size());
  const size_t over =
      streamsWithoutBatchPlace(capacityLimit(), ttsConfig.maxBatchSize);
  if (over > 0 && ttsConfig.runner_type == config::ModelRunnerType::TT_TTS) {
    TT_LOG_WARN(
        "[TtsService] TTS_MAX_BATCH_SIZE={} is below the {} requests the "
        "service admits: {} of them have no place of their own in the "
        "scheduler. Under load a playing stream can wait for a place before "
        "its next chunk, and its audio is then late. Set TTS_MAX_BATCH_SIZE "
        "to at least {}.",
        ttsConfig.maxBatchSize, capacityLimit(), over, capacityLimit());
  }
  if (ttsConfig.splitChars > 0) {
    pieceRouter = std::make_unique<TtsPieceRouter>(
        [this](const domain::tts::TtsTask& task) { return pushTask(task); },
        [] { return tt::utils::TaskIDGenerator::generate(); });
    TT_LOG_INFO(
        "[TtsService] TTS_SPLIT_CHARS={}: longer texts are spoken as pieces "
        "of at most that many characters, cut at sentence ends, one after "
        "another on the same stream",
        ttsConfig.splitChars);
  }
  if (ttsConfig.maxNewTokensTextPercent > 0) {
    TT_LOG_INFO(
        "[TtsService] TTS_MAX_NEW_TOKENS_TEXT_PERCENT={}: a request generates "
        "at most {} speech tokens plus {}% of what its text is estimated to "
        "need (each piece of a split text on its own), and never more than "
        "TTS_MAX_NEW_TOKENS",
        ttsConfig.maxNewTokensTextPercent, ttsConfig.maxNewTokensTextBase,
        ttsConfig.maxNewTokensTextPercent);
  }
}

TtsService::~TtsService() { stop(); }

void TtsService::start() {
  if (running.exchange(true, std::memory_order_acq_rel)) {
    return;
  }

  std::vector<TtsCancelForwarder::TryPush> cancelQueues;
  for (auto& queue : queueManager->cancelQueues) {
    cancelQueues.emplace_back(
        [queue](uint32_t taskId) { return queue->tryPush(taskId); });
  }
  cancelForwarder = std::make_unique<TtsCancelForwarder>(std::move(cancelQueues));

  workerManager->start();
  audioThreads.reserve(queueManager->audioQueues.size());
  for (size_t workerIndex = 0; workerIndex < queueManager->audioQueues.size();
       ++workerIndex) {
    audioThreads.emplace_back(&TtsService::audioLoop, this, workerIndex);
  }
  TT_LOG_INFO("[TtsService] Started worker-backed service");
}

void TtsService::stop() {
  if (!running.exchange(false, std::memory_order_acq_rel)) {
    return;
  }

  if (queueManager && queueManager->taskQueue) {
    queueManager->taskQueue->shutdown();
  }
  if (queueManager) {
    for (auto& queue : queueManager->audioQueues) {
      queue->shutdown();
    }
  }

  workerManager->stop();
  for (auto& thread : audioThreads) {
    if (thread.joinable()) {
      thread.join();
    }
  }
  audioThreads.clear();
  if (pieceRouter) {
    pieceRouter->clear();
  }

  std::vector<StreamCallback> callbacksToCancel;
  {
    std::lock_guard<std::mutex> lock(mutex);
    callbacksToCancel.reserve(callbacks.size());
    for (auto& [_, callback] : callbacks) {
      callbacksToCancel.push_back(std::move(callback));
    }
    callbacks.clear();
  }

  for (const auto& callback : callbacksToCancel) {
    if (callback) {
      callback(domain::tts::TtsFinishReason::Cancelled);
    }
  }
  TT_LOG_INFO("[TtsService] Stopped");
}

bool TtsService::isModelReady() const {
  return running.load(std::memory_order_acquire) && workerManager->isReady();
}

SystemStatus TtsService::getSystemStatus() const {
  SystemStatus status;
  status.modelReady = isModelReady();
  status.queueSize = currentQueueSize();
  status.maxQueueSize = capacityLimit();
  status.workerInfo = workerManager->getWorkerInfo();
  return status;
}

std::string TtsService::runnerInUse() const {
  switch (ttsConfig.runner_type) {
    case config::ModelRunnerType::TT_TTS:
      return "tt_tts";
    case config::ModelRunnerType::MOCK_SCHEDULER:
      return "mock_tts";
    default:
      return config::toClientRunnerName(ttsConfig.runner_type);
  }
}

uint32_t TtsService::outputSampleRateHz() const {
  return ttsConfig.audioSampleRateHz;
}

uint16_t TtsService::outputChannels() const { return ttsConfig.audioChannels; }

bool TtsService::generate(domain::tts::TtsRequest request,
                          StreamCallback callback) {
  if (!callback) {
    throw std::invalid_argument("TTS stream callback must not be null");
  }
  if (!isModelReady()) {
    return false;
  }

  // Stamped before preprocessing so the traffic record's ttfc/total cover
  // the whole server-side life of the request, not just post-admission.
  const uint64_t receivedMonoUs = utils::tts_traffic::monoNowUs();

  // Built before admission so a rejected request is still described by the
  // same fields as an accepted one.
  utils::tts_traffic::ArrivalInfo arrival;
  arrival.taskId = request.task_id;
  arrival.text = &request.text;
  arrival.description = request.description.has_value() ? &*request.description : nullptr;
  arrival.speechIds = &request.promptSpeechIds;
  if (request.voiceSample.has_value()) {
    arrival.voicePcm = &request.voiceSample->wavPcm;
    arrival.voiceSampleRateHz = request.voiceSample->sampleRateHz;
    arrival.voiceChannels = request.voiceSample->channels;
  }
  arrival.clientRequestId =
      request.clientRequestId.has_value() ? &*request.clientRequestId : nullptr;
  arrival.wireFormat = request.wireFormat.c_str();
  arrival.receivedMonoUs = receivedMonoUs;
  arrival.capacity = capacityLimit();

  // A text over TTS_SPLIT_CHARS goes out as pieces on one stream. Its length
  // in bytes is never below its length in characters, so a text that fits in
  // bytes fits, and is not looked at.
  if (pieceRouter && request.text.size() > ttsConfig.splitChars) {
    std::vector<std::string> pieceTexts =
        utils::tts_split::splitText(request.text, ttsConfig.splitChars);
    if (pieceTexts.size() > 1) {
      return generatePieces(request, std::move(pieceTexts), std::move(callback),
                            arrival);
    }
  }

  // At capacity a request is turned away before its prompt is prepared, and
  // its record is written with the lock released: the audio thread takes this
  // lock for every chunk it delivers (see admitInOrder).
  std::optional<domain::tts::TtsTask> admitted;
  const AdmitResult admission = admitInOrder(
      mutex, capacityLimit(), [this] { return callbacks.size(); },
      [&] { return prepareTask(request); },
      [&](domain::tts::TtsTask&& prepared, size_t inflight) {
        arrival.inflightOnArrival = inflight;
        callbacks.emplace(prepared.task_id, std::move(callback));
        admitted = std::move(prepared);
      },
      [&](size_t inflight, const domain::tts::TtsTask* prepared) {
        arrival.inflightOnArrival = inflight;
        arrival.promptTokens = prepared != nullptr ? prepared->promptTokens.size() : 0;
        utils::tts_traffic::onRejected(arrival, "rejected_capacity");
      });
  if (admission != AdmitResult::Admitted) {
    throw QueueFullException{};
  }
  const domain::tts::TtsTask& task = *admitted;
  TT_LOG_INFO(
      "[TtsService] Prepared TTS task task_id={} promptTokens={} "
      "voiceWavPcm={}",
      task.task_id, task.promptTokens.size(), task.voiceWavPcm.size());
  arrival.promptTokens = task.promptTokens.size();
  utils::tts_traffic::onArrival(arrival);

  pushAdmitted(task.task_id, task);
  return true;
}

bool TtsService::generatePieces(const domain::tts::TtsRequest& request,
                                std::vector<std::string> pieceTexts,
                                StreamCallback callback,
                                utils::tts_traffic::ArrivalInfo& arrival) {
  using domain::tts::TtsTask;
  const uint32_t streamId = request.task_id;
  arrival.pieces = pieceTexts.size();
  auto promptTokens = [](const std::vector<TtsTask>& pieces) {
    size_t n = 0;
    for (const auto& p : pieces) {
      n += p.promptTokens.size();
    }
    return n;
  };

  // Admitted like one request: one place, however many pieces. Every piece's
  // prompt is prepared here, on the request's thread, so the audio thread
  // that sends the next piece only pushes it.
  std::optional<TtsTask> first;
  const AdmitResult admission = admitInOrder(
      mutex, capacityLimit(), [this] { return callbacks.size(); },
      [&] {
        std::vector<TtsTask> pieces;
        pieces.reserve(pieceTexts.size());
        domain::tts::TtsRequest piece = request;
        for (auto& text : pieceTexts) {
          piece.text = std::move(text);
          pieces.push_back(prepareTask(piece));
        }
        return pieces;
      },
      [&](std::vector<TtsTask>&& prepared, size_t inflight) {
        arrival.inflightOnArrival = inflight;
        arrival.promptTokens = promptTokens(prepared);
        callbacks.emplace(streamId, std::move(callback));
        first = pieceRouter->start(streamId, std::move(prepared));
      },
      [&](size_t inflight, const std::vector<TtsTask>* prepared) {
        arrival.inflightOnArrival = inflight;
        arrival.promptTokens =
            prepared != nullptr ? promptTokens(*prepared) : 0;
        utils::tts_traffic::onRejected(arrival, "rejected_capacity");
      });
  if (admission != AdmitResult::Admitted) {
    throw QueueFullException{};
  }
  // The workers know the pieces by their own task ids, never by this one.
  TT_LOG_INFO(
      "[TtsService] Prepared TTS task task_id={} as {} pieces of at most {} "
      "characters, promptTokens={} voiceWavPcm={}, first piece task_id={}",
      streamId, arrival.pieces, ttsConfig.splitChars, arrival.promptTokens,
      first->voiceWavPcm.size(), first->task_id);
  utils::tts_traffic::onArrival(arrival);

  // Only the first piece can be turned away here, before any audio: the
  // same 429 an unsplit request gets. Later pieces wait for room instead.
  pushAdmitted(streamId, *first);
  return true;
}

bool TtsService::pushTask(const domain::tts::TtsTask& task) {
  try {
    return queueManager->taskQueue->tryPush(
        tt::ipc::tts::TtsIpcTask::fromDomainTask(task));
  } catch (const std::exception& e) {
    // The queue throws for a task larger than one of its messages. Whoever
    // called decides what that ends; the sizes are known here.
    TT_LOG_WARN(
        "[TtsService] TTS task {} cannot be sent to the workers: {} (text {} "
        "bytes, {} prompt tokens, {} voice samples; one task message holds {} "
        "bytes)",
        task.task_id, e.what(), task.text.size(), task.promptTokens.size(),
        task.voiceWavPcm.size(),
        tt::ipc::tts::TtsTaskQueue::Queue::MAX_MSG_SIZE);
    throw;
  }
}

void TtsService::pushAdmitted(uint32_t requestId,
                              const domain::tts::TtsTask& task) {
  // The request holds a place and, when split, a stream in the router. A
  // request that is not going to run gives both back before the client hears
  // of it, whatever the reason: a place that is kept is lost until restart.
  auto giveBack = [&](const char* outcome) {
    if (pieceRouter) {
      pieceRouter->forget(requestId);
    }
    {
      std::lock_guard<std::mutex> lock(mutex);
      callbacks.erase(requestId);
    }
    utils::tts_traffic::onFinish(requestId, outcome);
  };
  bool pushed = false;
  try {
    pushed = pushTask(task);
  } catch (const std::exception&) {
    giveBack("rejected_task_size");
    throw std::invalid_argument(
        "TTS request is too large: its text and voice sample must fit in one "
        "task message of " +
        std::to_string(tt::ipc::tts::TtsTaskQueue::Queue::MAX_MSG_SIZE) +
        " bytes");
  }
  if (!pushed) {
    giveBack("rejected_task_queue");
    throw QueueFullException{};
  }
}

void TtsService::cancel(uint32_t taskId) {
  StreamCallback callback;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = callbacks.find(taskId);
    if (it != callbacks.end()) {
      callback = std::move(it->second);
      callbacks.erase(it);
    }
  }

  TT_LOG_DEBUG("[TtsService] Cancel requested for TTS task {}", taskId);
  // A split stream: the worker knows only the piece in flight; the pieces
  // after it are never sent.
  uint32_t workerTaskId = taskId;
  if (pieceRouter) {
    if (const auto inFlight = pieceRouter->cancel(taskId)) {
      workerTaskId = *inFlight;
    }
  }
  if (cancelForwarder) {
    // A full cancel queue holds the cancel for a retry: dropping it would
    // leave the stream generating for a client that is gone.
    cancelForwarder->retry();
    const uint64_t before = cancelForwarder->deferred();
    cancelForwarder->send(workerTaskId);
    const uint64_t after = cancelForwarder->deferred();
    if (after != before && before % 1000 == 0) {  // first, then every 1000th
      TT_LOG_WARN(
          "[TtsService] Cancel queue full; holding cancels for retry ({} so far)",
          after);
    }
  }
  if (callback) {
    // cancel() answers the client itself rather than going through
    // finishRequest, so the record has to be closed here or it leaks.
    utils::tts_traffic::onFinish(taskId, "cancelled");
    callback(domain::tts::TtsFinishReason::Cancelled);
  }
}

size_t TtsService::capacityLimit() const {
  const size_t taskCapacity = std::max<size_t>(ttsConfig.taskQueueCapacity, 1);
  const size_t userCapacity = std::max<size_t>(ttsConfig.maxUsers, 1);
  return std::min(taskCapacity, userCapacity);
}

size_t TtsService::currentQueueSize() const {
  std::lock_guard<std::mutex> lock(mutex);
  return callbacks.size();
}

domain::tts::TtsTask TtsService::prepareTask(
    const domain::tts::TtsRequest& request) {
  return requestPreprocessor.process(request);
}

void TtsService::audioLoop(size_t workerIndex) {
  TT_LOG_INFO("[TtsService] Audio drain thread started for worker {}",
              workerIndex);
  auto& queue = queueManager->audioQueues.at(workerIndex);
  tt::ipc::tts::TtsAudioChunkMessage message;
  auto& drainMeter = tt::utils::TtsDrainMeter::instance();
  auto* drainSlot = drainMeter.registerThisThread();
  using Pop = tt::ipc::tts::TtsAudioChunkQueue::Pop;
  while (running.load(std::memory_order_acquire)) {
    // Held cancels and held pieces are retried for every message, and on a
    // quiet server by the clock: a piece that waits for room in the task
    // queue must not also wait for some other stream's audio to arrive.
    const Pop pop = queue->popWithin(message, kHeldRetryPeriod);
    if (pop == Pop::Done) {
      break;
    }
    if (pop == Pop::Message) {
      tt::utils::TtsDrainMeter::onMessage(drainSlot, tt::utils::steadyNowUs());
    }
    if (cancelForwarder) {
      cancelForwarder->retry();
    }
    if (pieceRouter) {
      // A held piece that turned out too large for the queue: its stream
      // ends here, with an error.
      for (const auto& ended : pieceRouter->retry()) {
        endRequest(ended.streamId, ended.reason, ended.piecesNoAudio);
      }
    }
    if (pop == Pop::TimedOut) {
      continue;
    }
    if (message.isFinal()) {
      finishRequest(message.task_id, message.finishReason());
      continue;
    }
    const uint32_t taskId = message.task_id;
    deliverEvent(taskId, std::move(message).toDomainChunk());
  }
  drainMeter.unregister(drainSlot);
  TT_LOG_INFO("[TtsService] Audio drain thread stopped for worker {}",
              workerIndex);
}

bool TtsService::deliverEvent(uint32_t taskId, domain::tts::TtsEvent event) {
  if (pieceRouter) {
    if (auto* chunk = std::get_if<domain::tts::TtsAudioChunk>(&event)) {
      if (const auto routed = pieceRouter->onChunk(taskId, chunk->chunkIndex)) {
        taskId = routed->streamId;
        chunk->task_id = routed->streamId;
        chunk->chunkIndex = routed->chunkIndex;
      }
    }
  }
  StreamCallback callback;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = callbacks.find(taskId);
    if (it == callbacks.end()) {
      return false;
    }
    callback = it->second;
  }
  if (const auto* chunk = std::get_if<domain::tts::TtsAudioChunk>(&event)) {
    utils::tts_traffic::onChunk(taskId, chunk->chunkIndex,
                                chunk->samplesBf16.size(), chunk->sampleRateHz);
  }
  callback(std::move(event));
  return true;
}

void TtsService::finishRequest(uint32_t taskId,
                               domain::tts::TtsFinishReason reason) {
  uint32_t piecesNoAudio = 0;
  if (pieceRouter) {
    if (const auto routed = pieceRouter->onFinal(taskId, reason)) {
      if (reason == domain::tts::TtsFinishReason::NoAudio) {
        // The stream goes on without this part of the text and may well end
        // "completed": this line and the traffic record are what show it.
        TT_LOG_WARN(
            "[TtsService] TTS task_id={}: piece {} of {} (piece task_id={}) "
            "ended without audio and is left out of the stream, {} left out "
            "so far",
            routed->streamId, routed->piece, routed->pieces, taskId,
            routed->piecesNoAudio);
      }
      if (!routed->streamEnds) {
        return;  // the next piece has been sent; the stream goes on
      }
      taskId = routed->streamId;
      reason = routed->reason;
      piecesNoAudio = routed->piecesNoAudio;
    }
  }
  if (reason == domain::tts::TtsFinishReason::NoAudio) {
    // Not a piece of a split text: a request that gave no audio has failed.
    reason = domain::tts::TtsFinishReason::Error;
  }
  endRequest(taskId, reason, piecesNoAudio);
}

void TtsService::endRequest(uint32_t taskId,
                            domain::tts::TtsFinishReason reason,
                            uint32_t piecesNoAudio) {
  StreamCallback callback;
  {
    std::lock_guard<std::mutex> lock(mutex);
    auto it = callbacks.find(taskId);
    if (it == callbacks.end()) {
      return;
    }
    callback = std::move(it->second);
    callbacks.erase(it);
  }
  utils::tts_traffic::onFinish(taskId, finishReasonName(reason), piecesNoAudio);
  if (callback) {
    callback(reason);
  }
}

}  // namespace tt::services
