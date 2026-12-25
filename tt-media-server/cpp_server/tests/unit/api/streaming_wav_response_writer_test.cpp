// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

// The WAV writer behind a real local HTTP listener. A "drain" thread hands
// chunks to handleEvent the way the TTS service's audio drain thread does,
// interleaved across streams, and plain socket clients read the responses.

#include "api/response_writer/streaming_wav_response_writer.hpp"

#include <arpa/inet.h>
#include <drogon/drogon.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <trantor/net/EventLoopThread.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "ipc/tts_ipc.hpp"
#include "utils/audio_codec.hpp"

namespace {

using tt::api::StreamingWavResponseWriter;
using tt::domain::tts::TtsAudioChunk;
using tt::domain::tts::TtsEvent;
using tt::domain::tts::TtsFinishReason;

constexpr uint32_t kSampleRateHz = 24000;
constexpr uint16_t kChannels = 1;

// Writers created by the handler, by stream id.
struct Writers {
  std::mutex mutex;
  std::condition_variable changed;
  std::map<int, std::shared_ptr<StreamingWavResponseWriter>> byId;

  void add(int id, std::shared_ptr<StreamingWavResponseWriter> writer) {
    {
      std::lock_guard<std::mutex> lock(mutex);
      byId[id] = std::move(writer);
    }
    changed.notify_all();
  }

  // Waits until ids first .. first + count - 1 all have a writer.
  bool waitFor(int first, int count) {
    std::unique_lock<std::mutex> lock(mutex);
    return changed.wait_for(lock, std::chrono::seconds(10), [&] {
      for (int id = first; id < first + count; ++id) {
        if (byId.count(id) == 0) {
          return false;
        }
      }
      return true;
    });
  }
};

Writers& writers() {
  static Writers w;
  return w;
}

uint16_t gPort = 0;

// One drogon app per process: started before the tests, stopped after them.
class ServerEnvironment : public ::testing::Environment {
 public:
  void SetUp() override {
    auto& app = drogon::app();
    app.setLogLevel(trantor::Logger::kWarn)
        .disableSigtermHandling()
        .addListener("127.0.0.1", 0)
        .setThreadNum(2)
        .registerHandler(
            "/tts/{1}",
            [](const drogon::HttpRequestPtr& req,
               std::function<void(const drogon::HttpResponsePtr&)>&& callback,
               int id) {
              auto writer = StreamingWavResponseWriter::create(
                  trantor::EventLoop::getEventLoopOfCurrentThread(),
                  {.task_id = static_cast<uint32_t>(id),
                   .sampleRateHz = kSampleRateHz,
                   .channels = kChannels,
                   .onCancelRequest = {},
                   .connection = req->getConnectionPtr()});
              writer->start(std::move(callback));
              writers().add(id, writer);
            },
            {drogon::Get});
    auto started = std::make_shared<std::promise<void>>();
    app.registerBeginningAdvice([started] { started->set_value(); });
    server_ = std::thread([] { drogon::app().run(); });
    started->get_future().wait();
    for (const auto& addr : app.getListeners()) {
      gPort = addr.toPort();
    }
  }

  void TearDown() override {
    drogon::app().quit();
    if (server_.joinable()) {
      server_.join();
    }
  }

 private:
  std::thread server_;
};

const auto* const kEnv =
    ::testing::AddGlobalTestEnvironment(new ServerEnvironment);

struct Response {
  int status = 0;
  std::string body;    // de-chunked
  bool ended = false;  // chunked terminator seen
};

// GET /tts/<id> on a plain socket; reads the chunked body to its terminator.
Response fetch(int id) {
  Response r;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  timeval tv{.tv_sec = 20, .tv_usec = 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(gPort);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return r;
  }
  const std::string request =
      "GET /tts/" + std::to_string(id) + " HTTP/1.1\r\nHost: localhost\r\n\r\n";
  ::send(fd, request.data(), request.size(), 0);

  std::string in;
  size_t pos = 0;
  auto need = [&](size_t n) {
    char buf[65536];
    while (in.size() < pos + n) {
      const ssize_t got = ::recv(fd, buf, sizeof(buf), 0);
      if (got <= 0) {
        return false;
      }
      in.append(buf, static_cast<size_t>(got));
    }
    return true;
  };
  auto line = [&](std::string& out) {
    for (;;) {
      const size_t end = in.find("\r\n", pos);
      if (end != std::string::npos) {
        out = in.substr(pos, end - pos);
        pos = end + 2;
        return true;
      }
      if (!need(in.size() - pos + 1)) {
        return false;
      }
    }
  };

  std::string text;
  if (!line(text) || text.size() < 12) {
    ::close(fd);
    return r;
  }
  r.status = std::stoi(text.substr(9, 3));
  while (line(text) && !text.empty()) {
  }
  while (line(text)) {
    const size_t size = std::stoul(text, nullptr, 16);
    if (size == 0) {
      r.ended = true;
      break;
    }
    if (!need(size + 2)) {
      break;
    }
    r.body.append(in, pos, size);
    pos += size + 2;
  }
  ::close(fd);
  return r;
}

// Chunk k of stream s: lengths vary (one empty chunk), values walk through
// all 65536 bf16 patterns in a scrambled order.
std::vector<uint16_t> chunkSamples(int s, int k, uint32_t& counter) {
  const size_t length = k == 5 ? 0 : 200 + (k * 997 + s * 131) % 3800;
  std::vector<uint16_t> samples(length);
  for (auto& v : samples) {
    v = static_cast<uint16_t>((counter++ * 40503u) & 0xFFFFu);
  }
  return samples;
}

}  // namespace

// Every stream gets the WAV header and then exactly the PCM16 bytes of its
// own chunks, in order, with the conversion now on the connection's loop.
TEST(StreamingWavResponseWriter, StreamsReceiveTheirBytesInOrder) {
  ASSERT_NE(gPort, 0);
  constexpr int kStreams = 6;
  constexpr int kChunks = 40;

  std::vector<std::future<Response>> clients;
  // Fresh ids on every run, so a repeated test never finds old writers.
  static int nextId = 100;
  const int first = nextId;
  nextId += kStreams;
  for (int s = 0; s < kStreams; ++s) {
    clients.push_back(std::async(std::launch::async, fetch, first + s));
  }
  ASSERT_TRUE(writers().waitFor(first, kStreams));

  std::vector<std::shared_ptr<StreamingWavResponseWriter>> ws;
  {
    std::lock_guard<std::mutex> lock(writers().mutex);
    for (int s = 0; s < kStreams; ++s) {
      ws.push_back(writers().byId.at(first + s));
    }
  }

  std::vector<std::string> expected(kStreams);
  std::thread drain([&] {
    std::vector<uint32_t> counters(kStreams);
    for (int s = 0; s < kStreams; ++s) {
      counters[s] = static_cast<uint32_t>(s) * 9973u;
      expected[s] = tt::utils::audio_codec::makeStreamingPcm16WavHeader(
          kSampleRateHz, kChannels);
    }
    for (int k = 0; k < kChunks; ++k) {
      for (int s = 0; s < kStreams; ++s) {
        TtsAudioChunk chunk;
        chunk.task_id = static_cast<uint32_t>(first + s);
        chunk.chunkIndex = static_cast<uint32_t>(k);
        chunk.samplesBf16 = chunkSamples(s, k, counters[s]);
        chunk.sampleRateHz = kSampleRateHz;
        chunk.channels = kChannels;
        expected[s] +=
            tt::utils::audio_codec::bf16SamplesToPcm16Bytes(chunk.samplesBf16);
        TtsEvent event = std::move(chunk);
        ws[s]->handleEvent(std::move(event));
      }
    }
    for (int s = 0; s < kStreams; ++s) {
      ws[s]->handleEvent(TtsEvent{TtsFinishReason::Completed});
    }
  });
  drain.join();

  for (int s = 0; s < kStreams; ++s) {
    const Response r = clients[s].get();
    EXPECT_EQ(r.status, 200) << "stream " << s;
    EXPECT_TRUE(r.ended) << "stream " << s;
    EXPECT_EQ(r.body.size(), expected[s].size()) << "stream " << s;
    EXPECT_TRUE(r.body == expected[s]) << "stream " << s << " bytes differ";
  }
  std::lock_guard<std::mutex> lock(writers().mutex);
  for (int s = 0; s < kStreams; ++s) {
    writers().byId.erase(first + s);
  }
}

// The drain side passes the samples along instead of copying them: the popped
// message hands its samples to the chunk, and handleEvent takes them from the
// event without converting them on the calling thread.
TEST(StreamingWavResponseWriter, DrainSideMovesTheSamples) {
  trantor::EventLoopThread loopThread;
  loopThread.run();
  auto writer = StreamingWavResponseWriter::create(
      loopThread.getLoop(), {.task_id = 7,
                             .sampleRateHz = kSampleRateHz,
                             .channels = kChannels,
                             .onCancelRequest = {},
                             .connection = {}});

  tt::ipc::tts::TtsAudioChunkMessage message;
  message.task_id = 7;
  message.samplesBf16.assign(4096, 0x3F00);
  TtsAudioChunk chunk = std::move(message).toDomainChunk();
  EXPECT_EQ(chunk.samplesBf16.size(), 4096u);
  // NOLINTNEXTLINE(bugprone-use-after-move): checking it was moved from
  EXPECT_TRUE(message.samplesBf16.empty());

  TtsEvent event = std::move(chunk);
  writer->handleEvent(std::move(event));
  // NOLINTNEXTLINE(bugprone-use-after-move): checking it was moved from
  EXPECT_TRUE(std::get<TtsAudioChunk>(event).samplesBf16.empty());

  std::promise<void> drained;
  loopThread.getLoop()->queueInLoop([&] { drained.set_value(); });
  drained.get_future().wait();
}
