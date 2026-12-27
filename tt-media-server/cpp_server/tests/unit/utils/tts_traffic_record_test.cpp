// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include <gtest/gtest.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <string>
#include <thread>

#include "utils/tts_traffic_log.hpp"

// What a record says, read back from the file. The log is one per process and
// takes its file from the environment the first time it is used, so these
// tests have a binary of their own: tts_traffic_log_test gives it a pipe.
namespace tt::utils::tts_traffic {
namespace {

// The capture file of this process, removed when the process ends.
struct LogFile {
  std::string path = testing::TempDir() + "tts_traffic_record_" +
                     std::to_string(::getpid()) + ".jsonl";
  LogFile() {
    ::unlink(path.c_str());
    ::setenv("TTS_TRAFFIC_LOG", path.c_str(), 1);
  }
  ~LogFile() { ::unlink(path.c_str()); }
};

const std::string& logPath() {
  static LogFile file;
  return file.path;
}

// Runs one request of `pieces` pieces through the log and returns its record.
// Records are written on the log's own thread, so the line is waited for.
std::string recordOf(size_t pieces, const char* outcome,
                     const size_t* piecesNoAudio) {
  static std::atomic<uint32_t> nextId{1};
  const std::string& path = logPath();
  EXPECT_TRUE(enabled());
  const uint32_t id = nextId++;
  const std::string text = "some text";
  const std::string name = "record-test-" + std::to_string(id);
  ArrivalInfo info;
  info.taskId = id;
  info.text = &text;
  info.clientRequestId = &name;
  info.wireFormat = "test";
  info.pieces = pieces;
  onArrival(info);
  onChunk(id, 0, 960, 48000);
  if (piecesNoAudio != nullptr) {
    onFinish(id, outcome, *piecesNoAudio);
  } else {
    onFinish(id, outcome);
  }

  const std::string mark = "\"client_request_id\":\"" + name + "\"";
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (std::chrono::steady_clock::now() < deadline) {
    std::ifstream in(path);
    for (std::string line; std::getline(in, line);) {
      // A line that ends at the end of the file has no newline yet: the log's
      // thread is still writing it, and it is read again on the next round.
      if (!in.eof() && line.find(mark) != std::string::npos) {
        return line;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  ADD_FAILURE() << "no record for " << name << " in " << path;
  return {};
}

bool has(const std::string& record, const std::string& part) {
  return record.find(part) != std::string::npos;
}

// A split request can end "completed" with part of its text never spoken: a
// piece the model gave no audio for is left out. The record says how many.
TEST(TtsTrafficRecord, ARequestSaysHowManyOfItsPiecesGaveNoAudio) {
  const size_t two = 2;
  const std::string completed = recordOf(4, "completed", &two);
  EXPECT_TRUE(has(completed, "\"outcome\":\"completed\"")) << completed;
  EXPECT_TRUE(has(completed, "\"pieces\":4")) << completed;
  EXPECT_TRUE(has(completed, "\"pieces_no_audio\":2")) << completed;

  // No piece gave audio: the request ends with an error, and says why.
  const size_t three = 3;
  const std::string failed = recordOf(3, "error", &three);
  EXPECT_TRUE(has(failed, "\"outcome\":\"error\"")) << failed;
  EXPECT_TRUE(has(failed, "\"pieces_no_audio\":3")) << failed;
}

// Like "pieces", the field is there only when it has something to say: the
// record of any other request is what it was before.
TEST(TtsTrafficRecord, ARequestThatSpokeEveryPieceHasNoSuchField) {
  const size_t none = 0;
  for (const size_t* count : {static_cast<const size_t*>(nullptr), &none}) {
    const std::string split = recordOf(3, "completed", count);
    EXPECT_TRUE(has(split, "\"pieces\":3")) << split;
    EXPECT_FALSE(has(split, "pieces_no_audio")) << split;
    const std::string whole = recordOf(1, "completed", count);
    EXPECT_TRUE(has(whole, "\"outcome\":\"completed\"")) << whole;
    EXPECT_FALSE(has(whole, "pieces")) << whole;
  }
}

}  // namespace
}  // namespace tt::utils::tts_traffic
