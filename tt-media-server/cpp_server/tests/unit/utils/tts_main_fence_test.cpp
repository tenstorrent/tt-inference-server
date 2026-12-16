// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "utils/tts_main_fence.hpp"

#include <gtest/gtest.h>
#include <pthread.h>
#include <signal.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <thread>

namespace tt::utils::tts_fence {
namespace {

namespace fs = std::filesystem;

std::vector<int> threadCpus(pid_t tid) {
  cpu_set_t mask;
  CPU_ZERO(&mask);
  EXPECT_EQ(::sched_getaffinity(tid, sizeof(mask), &mask), 0);
  return maskCpus(mask);
}

bool has(const std::vector<int>& cpus, int cpu) {
  return std::find(cpus.begin(), cpus.end(), cpu) != cpus.end();
}

pid_t gettid() { return static_cast<pid_t>(::syscall(SYS_gettid)); }

// Puts every thread of this process back on the mask it had.
struct MaskRestore {
  cpu_set_t saved;
  MaskRestore() { ::sched_getaffinity(0, sizeof(saved), &saved); }
  ~MaskRestore() {
    for (const std::string& t : numericEntries("/proc/self/task")) {
      ::sched_setaffinity(std::atoi(t.c_str()), sizeof(saved), &saved);
    }
  }
};

TEST(TtsMainFence, ParsesCpuLists) {
  EXPECT_EQ(parseCpuList("0-3,8,10-11\n"), (std::vector<int>{0, 1, 2, 3, 8, 10, 11}));
  EXPECT_EQ(parseCpuList("\t5"), std::vector<int>{5});
  EXPECT_TRUE(parseCpuList("3-1").empty());
  EXPECT_TRUE(parseCpuList("x").empty());
}

TEST(TtsMainFence, FindsTheWorkersPinnedThreadsInProc) {
  const fs::path root = fs::temp_directory_path() /
                        ("tts_main_fence_proc_" + std::to_string(::getpid()));
  fs::remove_all(root);
  auto task = [&](int pid, int tid, const char* cpus) {
    const fs::path dir = root / std::to_string(pid) / "task" / std::to_string(tid);
    fs::create_directories(dir);
    std::ofstream(dir / "status") << "Name:\tx\nCpus_allowed:\tff\nCpus_allowed_list:\t" << cpus
                                  << "\nMems_allowed_list:\t0\n";
  };
  task(100, 100, "0-63");  // the worker's main thread
  task(100, 101, "5");     // hot threads
  task(100, 102, "9");
  task(100, 103, "0-4,6-63");  // fenced by the scheduler
  task(200, 201, "12");        // a second worker
  EXPECT_EQ(pinnedCpusOf({100, 200, 300}, root.string()), (std::vector<int>{5, 9, 12}));
  EXPECT_TRUE(pinnedCpusOf({}, root.string()).empty());
  fs::remove_all(root);
}

TEST(TtsMainFence, TakesSiblingsOnlyFromTheAllowedCpus) {
  const CoreOf twoPerCore = [](int cpu) { return static_cast<long>(cpu % 32); };
  std::vector<int> all;
  for (int c = 0; c < 64; ++c) all.push_back(c);
  EXPECT_EQ(withSiblings({5, 40}, all, twoPerCore), (std::vector<int>{5, 8, 37, 40}));
  std::vector<int> low(all.begin(), all.begin() + 32);
  EXPECT_EQ(withSiblings({5, 40}, low, twoPerCore), (std::vector<int>{5, 8}));
}

TEST(TtsMainFence, SwitchIsTheSchedulersFenceSwitch) {
  ::setenv("TTS_CPU_FENCE", "0", 1);
  EXPECT_FALSE(MainFence::enabledFromEnv());
  ::setenv("TTS_CPU_FENCE", "1", 1);
  EXPECT_TRUE(MainFence::enabledFromEnv());
  ::unsetenv("TTS_CPU_FENCE");
  EXPECT_TRUE(MainFence::enabledFromEnv());
}

TEST(TtsMainFence, MovesEveryThreadOffAndGivesTheOldFenceBack) {
  MaskRestore restore;
  const std::vector<int> allowed = threadCpus(0);
  if (allowed.size() < 4) {
    GTEST_SKIP() << "needs 4 CPUs, have " << allowed.size();
  }
  std::atomic<pid_t> tid{0};
  std::atomic<bool> stop{false};
  std::thread before([&] {
    tid = gettid();
    while (!stop) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  });
  while (tid == 0) std::this_thread::yield();
  const int a = allowed[1];
  const int b = allowed[2];

  FenceResult r = refence({}, {a}, allowed, 2);
  EXPECT_TRUE(r.applied);
  EXPECT_GE(r.moved, 2);  // this thread and `before`
  EXPECT_FALSE(has(threadCpus(tid), a));
  EXPECT_FALSE(has(threadCpus(0), a));
  // A thread started now inherits the fenced mask.
  std::vector<int> child;
  std::thread([&] { child = threadCpus(0); }).join();
  EXPECT_FALSE(has(child, a));

  // The fence moves to `b`: `a` comes back, `b` goes.
  r = refence({a}, {b}, allowed, 2);
  EXPECT_TRUE(r.applied);
  EXPECT_TRUE(has(threadCpus(tid), a));
  EXPECT_FALSE(has(threadCpus(tid), b));

  // Too few CPUs would be left: nothing fenced, the old fence comes back.
  r = refence({b}, allowed, allowed, 2);
  EXPECT_FALSE(r.applied);
  EXPECT_EQ(threadCpus(tid), allowed);
  stop = true;
  before.join();
}

TEST(TtsMainFence, KeepsThisProcessOffAWorkersPinnedCoreAndItsSiblings) {
  MaskRestore restore;
  const std::vector<int> allowed = threadCpus(0);
  if (allowed.size() < 4) {
    GTEST_SKIP() << "needs 4 CPUs, have " << allowed.size();
  }
  const int hot = allowed.back();
  // The "worker": a child process that pins a thread to one CPU, as the
  // scheduler does with its hot threads, and waits.
  int ready[2];
  ASSERT_EQ(::pipe(ready), 0);
  const pid_t worker = ::fork();
  ASSERT_GE(worker, 0);
  if (worker == 0) {
    cpu_set_t one;
    CPU_ZERO(&one);
    CPU_SET(hot, &one);
    ::sched_setaffinity(0, sizeof(one), &one);
    (void)!::write(ready[1], "x", 1);
    ::pause();
    ::_exit(0);
  }
  char c;
  ASSERT_EQ(::read(ready[0], &c, 1), 1);

  MainFence fence;
  const std::string line = fence.tick({worker});
  const std::vector<int> fencedCpus = fence.fence();
  // Same state on the next pass: nothing to log.
  const std::string again = fence.tick({worker});
  const std::vector<int> fencedMask = threadCpus(0);

  ::kill(worker, SIGKILL);
  ::waitpid(worker, nullptr, 0);
  ::close(ready[0]);
  ::close(ready[1]);
  // The worker is gone: the fence goes too, and the CPUs come back.
  const std::string gone = fence.tick({worker});

  EXPECT_TRUE(again.empty()) << again;
  EXPECT_NE(gone.find("TTS main fence: waiting"), std::string::npos) << gone;
  EXPECT_EQ(threadCpus(0), allowed);
  EXPECT_NE(line.find("TTS main fence: on"), std::string::npos) << line;
  EXPECT_NE(line.find("worker hot CPUs " + std::to_string(hot)), std::string::npos) << line;
  const std::vector<int> expected = withSiblings({hot}, allowed, sysfsCoreOf);
  EXPECT_EQ(fencedCpus, expected);
  for (int cpu : expected) {
    EXPECT_FALSE(has(fencedMask, cpu)) << cpu;
  }
}

}  // namespace
}  // namespace tt::utils::tts_fence
