// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/tts_traffic_log.hpp"

#include <fcntl.h>
#include <gtest/gtest.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

namespace tt::utils::tts_traffic {
namespace {

// The capture file is a pipe whose reader stops reading, as a stalled network
// file system would: the writer thread blocks on it. Finishing requests (what
// the audio delivery thread does) must still return at once, records past the
// writer's queue are dropped and counted, and the rest arrive once the file
// moves again.
TEST(TtsTrafficLog, FinishingARequestNeverWaitsOnTheFile) {
  const std::string path = testing::TempDir() + "tts_traffic_fifo_" + std::to_string(::getpid());
  ::unlink(path.c_str());
  ASSERT_EQ(::mkfifo(path.c_str(), 0600), 0);

  std::atomic<bool> readNow{false};
  std::atomic<size_t> lines{0};
  std::atomic<bool> readerDone{false};
  std::thread reader([&] {
    const int fd = ::open(path.c_str(), O_RDONLY);  // waits for the log to open it
    while (!readNow.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    char buf[65536];
    ssize_t n;
    while ((n = ::read(fd, buf, sizeof(buf))) > 0) {
      lines += static_cast<size_t>(std::count(buf, buf + n, '\n'));
    }
    ::close(fd);
    readerDone = true;
  });

  ASSERT_EQ(::setenv("TTS_TRAFFIC_LOG", path.c_str(), 1), 0);
  ASSERT_TRUE(enabled());

  constexpr uint32_t kRequests = 6000;
  const std::string text(300, 'x');
  int64_t slowestUs = 0;
  for (uint32_t id = 1; id <= kRequests; ++id) {
    ArrivalInfo info;
    info.taskId = id;
    info.text = &text;
    info.wireFormat = "test";
    onArrival(info);
    for (uint32_t c = 0; c < 20; ++c) {
      onChunk(id, c, 960, 48000);
    }
    const auto t0 = std::chrono::steady_clock::now();
    onFinish(id, "completed");
    slowestUs = std::max<int64_t>(
        slowestUs,
        std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count());
  }
  // Six thousand records cannot fit in the pipe and the writer's queue.
  EXPECT_LT(slowestUs, 5000) << "onFinish waited on the file";
  const uint64_t dropped = droppedRecords();
  EXPECT_GT(dropped, 0u);
  EXPECT_LT(dropped, static_cast<uint64_t>(kRequests));

  readNow = true;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(20);
  while (lines.load() < kRequests - dropped && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(lines.load(), kRequests - dropped);
  reader.detach();  // the log keeps the pipe open until the process exits
  ::unsetenv("TTS_TRAFFIC_LOG");
}

}  // namespace
}  // namespace tt::utils::tts_traffic
