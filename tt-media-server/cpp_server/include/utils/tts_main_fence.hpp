// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <dirent.h>
#include <sched.h>
#include <sys/types.h>

#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

// The main process's half of the TTS CPU fence. The scheduler in each worker
// pins its busy-polling hot threads, one CPU each, and keeps the worker's
// other threads off those cores (TTS_CPU_FENCE). The main process (HTTP I/O
// loops, the audio drain thread, the capture writer) is a separate process
// that fence cannot reach: here it keeps itself off the same cores. The CPUs
// come from the workers themselves: a worker thread whose affinity is exactly
// one CPU is a hot thread (nothing else in the worker pins), so no second
// busy sample is taken here.
namespace tt::utils::tts_fence {

// "0-3,8,10-11" -> {0,1,2,3,8,10,11}. Empty when the text does not parse.
inline std::vector<int> parseCpuList(const std::string& text) {
  std::vector<int> cpus;
  std::stringstream in(text);
  std::string part;
  while (std::getline(in, part, ',')) {
    part.erase(std::remove_if(part.begin(), part.end(),
                              [](char c) { return c == ' ' || c == '\t' || c == '\n'; }),
               part.end());
    if (part.empty()) {
      continue;
    }
    char* end = nullptr;
    const long lo = std::strtol(part.c_str(), &end, 10);
    long hi = lo;
    if (*end == '-') {
      hi = std::strtol(end + 1, &end, 10);
    }
    if (*end != '\0' || lo < 0 || hi < lo || hi > 4095) {
      return {};
    }
    for (long cpu = lo; cpu <= hi; ++cpu) {
      cpus.push_back(static_cast<int>(cpu));
    }
  }
  std::sort(cpus.begin(), cpus.end());
  cpus.erase(std::unique(cpus.begin(), cpus.end()), cpus.end());
  return cpus;
}

inline std::string formatCpuList(const std::vector<int>& cpus) {
  std::string out;
  for (int cpu : cpus) {
    out += (out.empty() ? "" : ",") + std::to_string(cpu);
  }
  return out.empty() ? "none" : out;
}

inline std::vector<std::string> numericEntries(const std::string& dir) {
  std::vector<std::string> names;
  if (DIR* d = ::opendir(dir.c_str())) {
    while (const dirent* e = ::readdir(d)) {
      if (std::atoi(e->d_name) > 0) {
        names.emplace_back(e->d_name);
      }
    }
    ::closedir(d);
  }
  return names;
}

// CPUs that a thread of one of `pids` is pinned to, alone. Threads and
// processes that went away while reading are skipped.
inline std::vector<int> pinnedCpusOf(const std::vector<pid_t>& pids,
                                     const std::string& procRoot = "/proc") {
  std::vector<int> pinned;
  for (pid_t pid : pids) {
    const std::string taskDir = procRoot + "/" + std::to_string(pid) + "/task";
    for (const std::string& tid : numericEntries(taskDir)) {
      std::ifstream status(taskDir + "/" + tid + "/status");
      std::string line;
      while (std::getline(status, line)) {
        if (line.rfind("Cpus_allowed_list:", 0) == 0) {
          const std::vector<int> cpus = parseCpuList(line.substr(18));
          if (cpus.size() == 1) {
            pinned.push_back(cpus.front());
          }
          break;
        }
      }
    }
  }
  std::sort(pinned.begin(), pinned.end());
  pinned.erase(std::unique(pinned.begin(), pinned.end()), pinned.end());
  return pinned;
}

// Physical core of a CPU, as the scheduler's fence reads it: CPUs with the
// same value are SMT siblings; a CPU without topology files is its own core.
using CoreOf = std::function<long(int cpu)>;

inline long sysfsCoreOf(int cpu) {
  auto read = [cpu](const char* file) {
    std::ifstream in("/sys/devices/system/cpu/cpu" + std::to_string(cpu) +
                     "/topology/" + file);
    long v = -1;
    in >> v;
    return in ? v : -1L;
  };
  const long package = read("physical_package_id");
  const long core = read("core_id");
  return package < 0 || core < 0 ? -1L - cpu : package * 1000000L + core;
}

// The CPUs of `allowed` that share a physical core with a pinned CPU.
inline std::vector<int> withSiblings(const std::vector<int>& pinned,
                                     const std::vector<int>& allowed,
                                     const CoreOf& coreOf) {
  std::vector<long> cores;
  for (int cpu : pinned) {
    cores.push_back(coreOf(cpu));
  }
  std::vector<int> fence;
  for (int cpu : allowed) {
    if (std::find(cores.begin(), cores.end(), coreOf(cpu)) != cores.end()) {
      fence.push_back(cpu);
    }
  }
  return fence;
}

inline std::vector<int> maskCpus(const cpu_set_t& mask) {
  std::vector<int> cpus;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &mask)) {
      cpus.push_back(cpu);
    }
  }
  return cpus;
}

struct FenceResult {
  bool applied = false;  // false: too few CPUs would be left, fence not set
  int threads = 0;       // threads of the process seen
  int moved = 0;         // threads whose mask changed
};

// For every thread of this process: gives back the CPUs of `previous` (an
// earlier fence) that are in `allowed`, then takes out `fence`. A thread keeps
// the rest of its own mask; one left with nothing gets `allowed` minus the
// fence. When fewer than `minLeft` CPUs of `allowed` would remain, only gives
// back `previous`.
inline FenceResult refence(const std::vector<int>& previous,
                           const std::vector<int>& fence,
                           const std::vector<int>& allowed, size_t minLeft,
                           const std::string& taskDir = "/proc/self/task") {
  FenceResult r;
  auto inFence = [&](int cpu) {
    return std::find(fence.begin(), fence.end(), cpu) != fence.end();
  };
  cpu_set_t rest;
  CPU_ZERO(&rest);
  size_t left = 0;
  for (int cpu : allowed) {
    if (!inFence(cpu)) {
      CPU_SET(cpu, &rest);
      ++left;
    }
  }
  r.applied = !fence.empty() && left >= minLeft;
  for (const std::string& name : numericEntries(taskDir)) {
    const pid_t tid = static_cast<pid_t>(std::atoi(name.c_str()));
    ++r.threads;
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(tid, sizeof(mask), &mask) != 0) {
      continue;
    }
    cpu_set_t next = mask;
    for (int cpu : previous) {
      if (std::find(allowed.begin(), allowed.end(), cpu) != allowed.end()) {
        CPU_SET(cpu, &next);
      }
    }
    if (r.applied) {
      for (int cpu : fence) {
        CPU_CLR(cpu, &next);
      }
      if (CPU_COUNT(&next) == 0) {
        next = rest;
      }
    }
    if (!CPU_EQUAL(&next, &mask) &&
        ::sched_setaffinity(tid, sizeof(next), &next) == 0) {
      ++r.moved;
    }
  }
  return r;
}

// Run from a thread of the main process every few seconds with the live
// worker pids. Re-reads the workers' pinned CPUs each time (a restarted worker
// may pick others) and re-applies the fence, which also catches threads
// started since.
class MainFence {
 public:
  // TTS_CPU_FENCE, the switch the scheduler's fence uses: 0 turns both off.
  static bool enabledFromEnv() {
    const char* v = std::getenv("TTS_CPU_FENCE");
    return v == nullptr || std::string(v) != "0";
  }

  explicit MainFence(CoreOf coreOf = sysfsCoreOf) : coreOf_(std::move(coreOf)) {
    cpu_set_t mask;
    CPU_ZERO(&mask);
    if (::sched_getaffinity(0, sizeof(mask), &mask) == 0) {
      allowed_ = maskCpus(mask);
    }
  }

  // A line to log when what the fence does changed, else empty.
  std::string tick(const std::vector<pid_t>& workerPids,
                   const std::string& procRoot = "/proc",
                   const std::string& taskDir = "/proc/self/task") {
    const std::vector<int> pinned = pinnedCpusOf(workerPids, procRoot);
    const std::vector<int> fence =
        pinned.empty() ? std::vector<int>{} : withSiblings(pinned, allowed_, coreOf_);
    const size_t minLeft = std::max<size_t>(2, allowed_.size() / 4);
    const FenceResult r = refence(fence_, fence, allowed_, minLeft, taskDir);
    fence_ = r.applied ? fence : std::vector<int>{};
    std::string state;
    if (pinned.empty()) {
      state = "waiting (no pinned worker threads yet)";
    } else if (!r.applied) {
      state = "off (too few CPUs left)";
    } else {
      state = "on";
    }
    if (state == lastState_ && pinned == lastPinned_) {
      return {};
    }
    lastState_ = state;
    lastPinned_ = pinned;
    std::string pids;
    for (pid_t pid : workerPids) {
      pids += (pids.empty() ? "" : ",") + std::to_string(pid);
    }
    return "TTS main fence: " + state + ", worker pids " + (pids.empty() ? "none" : pids) +
           ", worker hot CPUs " + formatCpuList(pinned) + ", kept off " +
           formatCpuList(fence_) + " of " + std::to_string(allowed_.size()) +
           " CPUs, " + std::to_string(r.moved) + " of " + std::to_string(r.threads) +
           " threads moved";
  }

  const std::vector<int>& fence() const { return fence_; }

 private:
  CoreOf coreOf_;
  std::vector<int> allowed_;
  std::vector<int> fence_;
  std::vector<int> lastPinned_;
  std::string lastState_;
};

}  // namespace tt::utils::tts_fence
