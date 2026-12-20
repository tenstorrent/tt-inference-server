// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include "runtime/runners/runner_base.hpp"

namespace tt::runners {

/** Direct-call runner owned by an in-process service; the service maps
 *  exceptions thrown from `run()` to error responses. */
template <typename Request, typename Response>
class IMediaRunner : public IRunnerBase {
 public:
  virtual Response run(const Request& request) = 0;
  /** Canary-monitor probe; see MediaIpcRunner::healthCheck. */
  virtual bool healthCheck(bool /*deep*/) { return true; }
};

}  // namespace tt::runners
