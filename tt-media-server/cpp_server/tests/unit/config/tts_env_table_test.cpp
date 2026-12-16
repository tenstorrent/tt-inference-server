// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

// Every environment variable the TTS server reads, with the setting it must
// reach. ttsEngineConfig() reads the environment once per process, so each row
// runs in its own child process with only its own variables set.
//
// The scheduler in the worker reads some settings under its own names too,
// and applies them after the server has filled its parameters. Those are
// listed in kEngineWins: the server name still reaches TtsConfig, but while
// the engine name is set the server name does nothing.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "config/runner_config.hpp"
#include "config/settings.hpp"

extern char** environ;

namespace tt::config {
namespace {

namespace fs = std::filesystem;

struct EnvRow {
  const char* name;
  const char* value;
  std::function<bool(const TtsConfig&)> reached;
  std::vector<std::pair<const char*, const char*>> alongside = {};
};

bool near(float a, float b) { return std::fabs(a - b) < 1e-6F; }

const std::vector<EnvRow>& rows() {
  static const std::vector<EnvRow> table = {
      {"MODEL_RUNNER_TYPE", "mock_tts",
       [](const TtsConfig& c) { return c.runner_type == ModelRunnerType::MOCK_SCHEDULER; }},
      {"TTS_MAX_BATCH_SIZE", "7", [](const TtsConfig& c) { return c.maxBatchSize == 7; }},
      {"TTS_PAGE_WIDTH", "4", [](const TtsConfig& c) { return c.pageWidth == 4; }},
      {"TTS_MAX_USERS", "1234", [](const TtsConfig& c) { return c.maxUsers == 1234; }},
      {"TTS_CONNECT_TIMEOUT_MS", "4321",
       [](const TtsConfig& c) { return c.connectTimeoutMs == 4321; }},
      {"TTS_OUTPUT_HANG_TIMEOUT_MS", "9876",
       [](const TtsConfig& c) { return c.outputHangTimeoutMs == 9876; }},
      {"TTS_TASK_QUEUE_CAPACITY", "777",
       [](const TtsConfig& c) { return c.taskQueueCapacity == 777; }},
      {"TTS_AUDIO_QUEUE_CAPACITY", "555",
       [](const TtsConfig& c) { return c.audioQueueCapacity == 555; }},
      {"TTS_CANCEL_QUEUE_CAPACITY", "333",
       [](const TtsConfig& c) { return c.cancelQueueCapacity == 333; }},
      {"TTS_PREPROCESS_TOKENIZERS", "3",
       [](const TtsConfig& c) { return c.preprocessTokenizers == 3; }},
      {"TTS_TEMPERATURE", "0.7", [](const TtsConfig& c) { return near(c.temperature, 0.7F); }},
      {"TTS_TOP_P", "0.8", [](const TtsConfig& c) { return near(c.topP, 0.8F); }},
      {"TTS_TOP_K", "33", [](const TtsConfig& c) { return c.topK == 33; }},
      {"TTS_REPETITION_PENALTY", "1.3",
       [](const TtsConfig& c) { return near(c.repetitionPenalty, 1.3F); }},
      {"TTS_FREQUENCY_PENALTY", "0.4",
       [](const TtsConfig& c) { return near(c.frequencyPenalty, 0.4F); }},
      {"TTS_FIRST_CHUNK_TOKENS", "19", [](const TtsConfig& c) { return c.firstChunkTokens == 19; }},
      {"TTS_SECOND_CHUNK_TOKENS", "29",
       [](const TtsConfig& c) { return c.secondChunkTokens == 29; }},
      {"TTS_CHUNK_TOKENS", "41", [](const TtsConfig& c) { return c.chunkTokens == 41; }},
      {"TTS_FC_P50_MS", "61", [](const TtsConfig& c) { return c.fcP50Ms == 61; }},
      {"TTS_FC_P99_MS", "222", [](const TtsConfig& c) { return c.fcP99Ms == 222; }},
      {"TTS_SC_P99_MS", "333", [](const TtsConfig& c) { return c.scP99Ms == 333; }},
      {"TTS_TC_P99_MS", "444", [](const TtsConfig& c) { return c.tcP99Ms == 444; }},
      {"TTS_TC4_P99_MS", "555", [](const TtsConfig& c) { return c.tc4P99Ms == 555; }},
      {"TTS_TOKENIZER_PATH", "/nonexistent/env-table/tokenizer.json",
       [](const TtsConfig& c) { return c.tokenizerPath == "/nonexistent/env-table/tokenizer.json"; }},
      {"TTS_BOS_TOKEN", "<|env_table|>",
       [](const TtsConfig& c) { return c.bosToken == "<|env_table|>"; }},
      {"TTS_ADD_BOS_TOKEN", "0", [](const TtsConfig& c) { return c.bosToken.empty(); },
       {{"TTS_BOS_TOKEN", "<|env_table|>"}}},
      {"TTS_VOICE_SAMPLE_RATE_HZ", "22050",
       [](const TtsConfig& c) { return c.voiceSampleRateHz == 22050; }},
      {"TTS_VOICE_CHANNELS", "2", [](const TtsConfig& c) { return c.voiceChannels == 2; }},
      {"TTS_AUDIO_SAMPLE_RATE_HZ", "24000",
       [](const TtsConfig& c) { return c.audioSampleRateHz == 24000; }},
      {"TTS_AUDIO_CHANNELS", "2", [](const TtsConfig& c) { return c.audioChannels == 2; }},
      {"TTS_ENCODER_ENABLED", "0", [](const TtsConfig& c) { return !c.encoderEnabled; }},
      {"TTS_MAX_NEW_TOKENS", "6000", [](const TtsConfig& c) { return c.maxNewTokens == 6000; }},
      {"TTS_ENCODER_TRANSPORT", "tcp", [](const TtsConfig& c) { return c.encoderTransport == "tcp"; },
       {{"TTS_ENCODER_PROXY_HOST", "encoder.test"}}},
      {"TTS_DECODER_TRANSPORT", "tcp", [](const TtsConfig& c) { return c.decoderTransport == "tcp"; },
       {{"TTS_DECODER_PROXY_HOST", "decoder.test"}}},
      {"TTS_ENCODER_PROXY_HOST", "encoder.test",
       [](const TtsConfig& c) { return c.encoderProxyHost == "encoder.test"; }},
      {"TTS_DECODER_PROXY_HOST", "decoder.test",
       [](const TtsConfig& c) { return c.decoderProxyHost == "decoder.test"; }},
      {"TTS_ENCODER_PROXY_PORT", "9101", [](const TtsConfig& c) { return c.encoderProxyPort == 9101; }},
      {"TTS_DECODER_PROXY_PORT", "9102", [](const TtsConfig& c) { return c.decoderProxyPort == 9102; }},
      {"TTS_ENCODER_SOCKET_DESCRIPTOR_PREFIX", "enc_table",
       [](const TtsConfig& c) { return c.encoderSocketDescriptorPrefix == "enc_table"; }},
      {"TTS_SPEECHLM_SOCKET_DESCRIPTOR_PREFIX", "lm_table",
       [](const TtsConfig& c) { return c.speechlmSocketDescriptorPrefix == "lm_table"; }},
      {"TTS_DECODER_SOCKET_DESCRIPTOR_PREFIX", "dec_table",
       [](const TtsConfig& c) { return c.decoderSocketDescriptorPrefix == "dec_table"; }},
      {"TTS_DECODER_SOCKET_PAIRS", "h0:d0,h1:d1",
       [](const TtsConfig& c) {
         return c.decoderSocketPairs.size() == 2 && c.decoderSocketPairs[1].h2dSocketId == "h1" &&
                c.decoderSocketPairs[1].d2hSocketId == "d1";
       }},
  };
  return table;
}

// Read by the server, but not into TtsConfig.
const std::map<std::string, std::string>& readElsewhere() {
  static const std::map<std::string, std::string> names = {
      {"TTS_TRAFFIC_LOG", "traffic capture file (tts_traffic_log.cpp)"},
      {"TTS_TRAFFIC_LOG_TEXT", "traffic capture text on/off (tts_traffic_log.cpp)"},
      {"TTS_CPU_FENCE", "main-process fence, the scheduler's own switch (tts_main_fence.hpp)"},
  };
  return names;
}

// Server name -> the scheduler's names that win over it when set. The server
// fills the scheduler parameters; the scheduler then applies its own
// environment (apply_tts_env_overrides in tts_types.hpp).
struct EngineWins {
  const char* serverName;
  std::vector<const char*> engineNames;
};
const std::vector<EngineWins>& engineWins() {
  static const std::vector<EngineWins> table = {
      {"TTS_FIRST_CHUNK_TOKENS", {"TTS_CHUNK_TIERS", "TTS_CHUNK_TOKENS_1"}},
      {"TTS_SECOND_CHUNK_TOKENS", {"TTS_CHUNK_TIERS", "TTS_CHUNK_TOKENS_2"}},
      {"TTS_CHUNK_TOKENS", {"TTS_CHUNK_TIERS", "TTS_CHUNK_TOKENS_3"}},
      {"TTS_SC_P99_MS", {"TTS_SC_DEADLINE_US"}},
      {"TTS_TC_P99_MS", {"TTS_TC_DEADLINE_US"}},
      {"TTS_TC4_P99_MS", {"TTS_FOURTH_PLUS_DEADLINE_US"}},
  };
  return table;
}

// Scheduler fields that replace others when set (not a plain overwrite).
const std::map<std::string, std::vector<std::string>>& replaces() {
  static const std::map<std::string, std::vector<std::string>> fields = {
      {"chunkTiers", {"first_chunk_tokens", "sc_chunk_tokens", "tc_chunk_tokens"}},
  };
  return fields;
}

std::string readFile(const fs::path& path) {
  std::ifstream in(path);
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}

// Runs in the child: an environment with only this row's variables.
[[noreturn]] void runRow(const EnvRow& row) {
  std::vector<std::string> drop;
  for (char** e = environ; *e != nullptr; ++e) {
    const std::string kv(*e);
    const std::string name = kv.substr(0, kv.find('='));
    if (name.rfind("TTS_", 0) == 0 || name == "MODEL_RUNNER_TYPE") {
      drop.push_back(name);
    }
  }
  for (const std::string& name : drop) {
    ::unsetenv(name.c_str());
  }
  // No tokenizer config lookup outside the test.
  ::setenv("TTS_TOKENIZER_PATH", "/nonexistent/env-table/tokenizer.json", 1);
  for (const auto& [name, value] : row.alongside) {
    ::setenv(name, value, 1);
  }
  ::setenv(row.name, row.value, 1);
  try {
    const TtsConfig config = ttsEngineConfig();
    if (!row.reached(config)) {
      std::fprintf(stderr, "%s=%s did not reach TtsConfig\n", row.name, row.value);
      std::_Exit(1);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "%s=%s threw: %s\n", row.name, row.value, e.what());
    std::_Exit(2);
  }
  std::_Exit(0);
}

TEST(TtsEnvTable, EveryServerVariableReachesTheConfig) {
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  for (const EnvRow& row : rows()) {
    EXPECT_EXIT(runRow(row), ::testing::ExitedWithCode(0), "") << row.name << "=" << row.value;
  }
}

TEST(TtsEnvTable, EveryTtsVariableTheServerReadsHasARow) {
  const fs::path root = TT_MEDIA_SERVER_SOURCE_DIR;
  std::set<std::string> known;
  for (const EnvRow& row : rows()) known.insert(row.name);
  for (const auto& [name, where] : readElsewhere()) known.insert(name);
  const std::regex literal("\"(TTS_[A-Z0-9_]+)\"");
  std::set<std::string> found;
  for (const char* dir : {"src", "include"}) {
    for (const auto& entry : fs::recursive_directory_iterator(root / dir)) {
      const std::string ext = entry.path().extension().string();
      if (!entry.is_regular_file() || (ext != ".cpp" && ext != ".hpp" && ext != ".h")) continue;
      const std::string text = readFile(entry.path());
      for (std::sregex_iterator it(text.begin(), text.end(), literal), end; it != end; ++it) {
        found.insert((*it)[1]);
        EXPECT_TRUE(known.count((*it)[1])) << (*it)[1] << " is read in " << entry.path()
                                           << " but has no row";
      }
    }
  }
  for (const EnvRow& row : rows()) {
    if (std::string(row.name).rfind("TTS_", 0) == 0) {
      EXPECT_TRUE(found.count(row.name)) << row.name << " has a row but the server no longer reads it";
    }
  }
}

TEST(TtsEnvTable, SettingsTheSchedulerOverridesAreListed) {
#ifndef TT_LLM_ENGINE_SOURCE_DIR_FOR_TESTS
  GTEST_SKIP() << "engine source not available to this build";
#else
  const fs::path engine = TT_LLM_ENGINE_SOURCE_DIR_FOR_TESTS;
  const std::string types =
      readFile(engine / "include/tt_llm_engine/scheduler/tts/tts_types.hpp");
  const auto begin = types.find("void apply_tts_env_overrides(");
  ASSERT_NE(begin, std::string::npos) << "apply_tts_env_overrides not found";
  const std::string overrides = types.substr(begin, types.find("\n}\n", begin) - begin);
  // Scheduler env name -> the parameter it sets.
  std::map<std::string, std::string> engineField;
  const std::regex set(R"re(env_\w+\("(TTS_[A-Z0-9_]+)"[^)]*\)\)\s*\{\s*p\.(\w+)\s*=)re");
  for (std::sregex_iterator it(overrides.begin(), overrides.end(), set), end; it != end; ++it) {
    engineField[(*it)[1]] = (*it)[2];
  }
  ASSERT_GT(engineField.size(), 10u) << "could not read apply_tts_env_overrides";

  // Parameters the server fills (makeEngineTtsParams), and from which name.
  const std::string factory = readFile(fs::path(TT_MEDIA_SERVER_SOURCE_DIR) /
                                       "src/runtime/runners/blaze_runner/blaze_tts_scheduler_factory.cpp");
  const auto fb = factory.find("makeEngineTtsParams(");
  ASSERT_NE(fb, std::string::npos);
  const std::string make = factory.substr(fb, factory.find("\n}\n", fb) - fb);
  std::set<std::string> serverFields;
  const std::regex assign(R"re(params\.(\w+)\s*=)re");
  for (std::sregex_iterator it(make.begin(), make.end(), assign), end; it != end; ++it) {
    serverFields.insert((*it)[1]);
  }

  std::map<std::string, std::set<std::string>> listed;  // engine name -> server names
  for (const EngineWins& w : engineWins()) {
    for (const char* e : w.engineNames) listed[e].insert(w.serverName);
    EXPECT_TRUE(std::any_of(rows().begin(), rows().end(),
                            [&](const EnvRow& r) { return std::string(r.name) == w.serverName; }))
        << w.serverName;
  }
  // Every scheduler name that overrides a parameter the server fills is listed,
  // and every listed one is still read by the scheduler.
  for (const auto& [name, field] : engineField) {
    std::vector<std::string> hit;
    if (serverFields.count(field)) hit.push_back(field);
    if (auto r = replaces().find(field); r != replaces().end()) {
      for (const std::string& f : r->second) {
        if (serverFields.count(f)) hit.push_back(f);
      }
    }
    if (!hit.empty()) {
      EXPECT_TRUE(listed.count(name)) << name << " overrides params." << hit.front()
                                      << ", which the server fills; add it to engineWins";
    }
  }
  for (const auto& [name, servers] : listed) {
    EXPECT_TRUE(engineField.count(name)) << name << " is listed but the scheduler no longer reads it";
  }
#endif
}

}  // namespace
}  // namespace tt::config
