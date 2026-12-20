// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "api/health_controller.hpp"

#include <chrono>

#include "config/settings.hpp"
#include "services/service_container.hpp"
#include "sockets/inter_server_service.hpp"
#include "utils/logger.hpp"

namespace tt::api {

namespace {

// Python BaseService.check_is_model_ready: with CANARY_GATE_READINESS on, a
// DEAD canary answers 503 on /tt-liveness and /health.
constexpr const char* K_CANARY_NOT_SERVING =
    "Canary monitor: model not serving";

bool canaryGatesOut(const tt::services::IService& service) {
  const auto canary = service.canaryStatus();
  return canary && canary->gateReadiness && !canary->alive;
}

drogon::HttpResponsePtr canaryNotServingResponse() {
  Json::Value body;
  body["detail"] = K_CANARY_NOT_SERVING;
  auto resp = drogon::HttpResponse::newHttpJsonResponse(body);
  resp->setStatusCode(drogon::k503ServiceUnavailable);
  return resp;
}

}  // namespace

HealthController::HealthController() {
  auto& container = tt::services::ServiceContainer::instance();
  service_ = container.configuredService();
  socket_ = container.socket();
  TT_LOG_INFO("[HealthController] Initialized (service={}, socket={})",
              (service_ ? "yes" : "no"), (socket_ ? "yes" : "no"));
}

void HealthController::health(
    const drogon::HttpRequestPtr&,
    std::function<void(const drogon::HttpResponsePtr&)>&& callback) const {
  Json::Value response;
  response["timestamp"] = static_cast<Json::Int64>(
      std::chrono::duration_cast<std::chrono::seconds>(
          std::chrono::system_clock::now().time_since_epoch())
          .count());

  if (service_ && canaryGatesOut(*service_)) {
    callback(canaryNotServingResponse());
    return;
  }

  bool hasAliveWorkers = false;
  bool hasReadyWorkers = false;
  std::string deadWorkerId;
  if (service_) {
    try {
      auto status = service_->getSystemStatus();
      for (const auto& w : status.workerInfo) {
        if (w.pid > 0 && !w.is_alive && deadWorkerId.empty()) {
          deadWorkerId = w.worker_id;
        }
        if (w.is_alive) {
          hasAliveWorkers = true;
        }
        if (w.is_ready) {
          hasReadyWorkers = true;
        }
      }
    } catch (const std::exception& e) {
      TT_LOG_ERROR("[HealthController] Failed to get worker status: {}",
                   e.what());
    }
  }

  bool socketHealthy = true;
  if (socket_) {
    response["socket_status"] = socket_->getStatus();
    // Under Dynamo routing, ZMQ is only for slot reservation and may connect
    // after this process is already serving Dynamo traffic. Treat an enabled
    // socket as healthy rather than requiring a live peer.
    socketHealthy = tt::config::dynamoRoutingEnabled() ? socket_->isEnabled()
                                                       : socket_->isConnected();
  }

  if (hasReadyWorkers && hasAliveWorkers && deadWorkerId.empty() &&
      socketHealthy) {
    response["status"] = "healthy";
    callback(drogon::HttpResponse::newHttpJsonResponse(response));
  } else if (!hasAliveWorkers) {
    response["status"] = "unhealthy";
    response["error"] = "no workers are alive";
    auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
    resp->setStatusCode(drogon::k503ServiceUnavailable);
    callback(resp);
  } else if (!deadWorkerId.empty()) {
    response["status"] = "unhealthy";
    response["error"] = "worker " + deadWorkerId + " is dead";
    auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
    resp->setStatusCode(drogon::k503ServiceUnavailable);
    callback(resp);
  } else if (!hasReadyWorkers) {
    response["status"] = "unhealthy";
    response["error"] = "no workers are ready";
    auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
    resp->setStatusCode(drogon::k503ServiceUnavailable);
    callback(resp);
  } else {
    response["status"] = "unhealthy";
    response["error"] = "socket not connected";
    auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
    resp->setStatusCode(drogon::k503ServiceUnavailable);
    callback(resp);
  }
}

void HealthController::ready(
    const drogon::HttpRequestPtr&,
    std::function<void(const drogon::HttpResponsePtr&)>&& callback) const {
  if (!service_) {
    Json::Value response;
    response["status"] = "alive";
    response["model_ready"] = false;
    response["error"] = "no service configured";
    auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
    resp->setStatusCode(drogon::k500InternalServerError);
    callback(resp);
    return;
  }

  try {
    if (canaryGatesOut(*service_)) {
      callback(canaryNotServingResponse());
      return;
    }
    auto status = service_->getSystemStatus();

    Json::Value response;
    response["status"] = "alive";
    response["model_ready"] = status.modelReady;
    response["queue_size"] = static_cast<Json::UInt64>(status.queueSize);
    response["max_queue_size"] = static_cast<Json::UInt64>(status.maxQueueSize);
    const std::string runnerInUse = service_->runnerInUse();
    if (!runnerInUse.empty()) {
      response["runner_in_use"] = runnerInUse;
    }

    if (const auto canary = service_->canaryStatus()) {
      response["canary_alive"] = canary->alive;
      response["canary_state"] = canary->state;
    }

    if (socket_) {
      response["socket_status"] = socket_->getStatus();
    }

    Json::Value workerInfo(Json::objectValue);
    std::string deadWorkerId;
    for (const auto& w : status.workerInfo) {
      Json::Value wj;
      wj["worker_id"] = w.worker_id;
      wj["is_ready"] = w.is_ready;
      wj["is_alive"] = w.is_alive;
      wj["pid"] = static_cast<Json::Int64>(w.pid);
      workerInfo[w.worker_id] = wj;
      if (w.pid > 0 && !w.is_alive && deadWorkerId.empty()) {
        deadWorkerId = w.worker_id;
      }
    }
    response["worker_info"] = workerInfo;

    if (!deadWorkerId.empty()) {
      response["status"] = "error";
      response["model_ready"] = false;
      response["error"] = "worker " + deadWorkerId + " is dead";
      auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
      resp->setStatusCode(drogon::k500InternalServerError);
      callback(resp);
      return;
    }

    auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
    if (!status.modelReady) {
      resp->setStatusCode(drogon::k503ServiceUnavailable);
    }
    callback(resp);
  } catch (const std::exception& e) {
    Json::Value response;
    response["status"] = "alive";
    response["model_ready"] = false;
    response["error"] = std::string("Liveness check failed: ") + e.what();
    auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
    resp->setStatusCode(drogon::k500InternalServerError);
    callback(resp);
  }
}

void HealthController::getMaxSessionCount(
    const drogon::HttpRequestPtr&,
    std::function<void(const drogon::HttpResponsePtr&)>&& callback) const {
  Json::Value response;
  response["max_session_count"] =
      static_cast<Json::UInt64>(tt::config::maxSessionsCount());
  callback(drogon::HttpResponse::newHttpJsonResponse(response));
}

void HealthController::setMaxSessionCount(
    const drogon::HttpRequestPtr& req,
    std::function<void(const drogon::HttpResponsePtr&)>&& callback) {
  try {
    auto json = req->getJsonObject();
    if (!json) {
      Json::Value response;
      response["error"] = "Request body must be JSON";
      auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
      resp->setStatusCode(drogon::k400BadRequest);
      callback(resp);
      return;
    }

    if (!json->isMember("max_session_count")) {
      Json::Value response;
      response["error"] = "Missing required field: max_session_count";
      auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
      resp->setStatusCode(drogon::k400BadRequest);
      callback(resp);
      return;
    }

    const auto& countValue = (*json)["max_session_count"];
    if ((!countValue.isUInt64() && !countValue.isInt64()) ||
        (countValue.isInt64() && countValue.asInt64() < 0)) {
      Json::Value response;
      response["error"] = "max_session_count must be a non-negative integer";
      auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
      resp->setStatusCode(drogon::k400BadRequest);
      callback(resp);
      return;
    }

    size_t newCount = static_cast<size_t>(countValue.asUInt64());

    TT_LOG_INFO("[HealthController] Setting max session count to {}", newCount);
    tt::config::setMaxSessionsCount(newCount);

    Json::Value response;
    response["max_session_count"] = static_cast<Json::UInt64>(newCount);
    response["status"] = "success";
    callback(drogon::HttpResponse::newHttpJsonResponse(response));
  } catch (const std::exception& e) {
    TT_LOG_ERROR("[HealthController] Failed to set max session count: {}",
                 e.what());
    Json::Value response;
    response["error"] =
        std::string("Failed to set max session count: ") + e.what();
    auto resp = drogon::HttpResponse::newHttpJsonResponse(response);
    resp->setStatusCode(drogon::k500InternalServerError);
    callback(resp);
  }
}

}  // namespace tt::api
