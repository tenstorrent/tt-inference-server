// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.

#pragma once

#include <drogon/drogon.h>
#include <json/json.h>

#include <string>

namespace tt::api {

// OpenAI-compatible error: {"error": {"message", "type", "param", "code"}}
inline drogon::HttpResponsePtr errorResponse(
    drogon::HttpStatusCode status, const std::string& message,
    const std::string& type, const Json::Value& param = Json::nullValue,
    const Json::Value& code = Json::nullValue) {
  Json::Value body;
  body["error"]["message"] = message;
  body["error"]["type"] = type;
  body["error"]["param"] = param;
  body["error"]["code"] = code;
  auto resp = drogon::HttpResponse::newHttpJsonResponse(body);
  resp->setStatusCode(status);
  return resp;
}

// The same error with the message also in `detail`, where FastAPI puts it:
// for the answers every route can give (auth, unknown path), which clients of
// the Python server's APIs read.
inline drogon::HttpResponsePtr errorResponseWithDetail(
    drogon::HttpStatusCode status, const std::string& message,
    const std::string& type) {
  Json::Value body;
  body["detail"] = message;
  body["error"]["message"] = message;
  body["error"]["type"] = type;
  body["error"]["param"] = Json::nullValue;
  body["error"]["code"] = Json::nullValue;
  auto resp = drogon::HttpResponse::newHttpJsonResponse(body);
  resp->setStatusCode(status);
  return resp;
}

}  // namespace tt::api
