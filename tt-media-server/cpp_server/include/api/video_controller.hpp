// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <drogon/HttpController.h>
#include <json/json.h>

#include <atomic>
#include <memory>

#include "services/video_service.hpp"
#include "domain/video/video_deployment.hpp"

namespace tt::api {

/** Text-to-video controller. Both Python modes are live on this process.
 *
 * Async (`USE_ASYNC_VIDEO` unset or true, or `?async=true`): POST returns 202
 * and a job id. The client polls GET /generations/{id}, then downloads the mp4.
 * Sync (`USE_ASYNC_VIDEO=false` or `?async=false`): POST stays open and the
 * body is the mp4 file, same as Python `FileResponse`. The file also stays on
 * disk. Image-to-video and Ref2VA come in on their own routes
 * (`/generations/i2v`, `/generations/i2v/upload`, `/generations/ref2va`), as in
 * Python: `/generations` is text-only. SyncAdvice 404s these routes unless
 * MODEL_SERVICE is video. */
class VideoController : public drogon::HttpController<VideoController> {
 public:
  // A route added here must also be registered in registerVideo()
  // (src/services/model_service_registration.cpp, `routes.registerRoute`), with
  // the path parameter written as `{job_id}`. Otherwise SyncAdvice rejects it
  // with 404 `route_not_found` and the controller is never reached.
  METHOD_LIST_BEGIN
  ADD_METHOD_TO(VideoController::generate, "/v1/videos/generations",
                drogon::Post);
  ADD_METHOD_TO(VideoController::generateI2V, "/v1/videos/generations/i2v",
                drogon::Post);
  ADD_METHOD_TO(VideoController::generateI2VUpload,
                "/v1/videos/generations/i2v/upload", drogon::Post);
  ADD_METHOD_TO(VideoController::generateRef2va,
                "/v1/videos/generations/ref2va", drogon::Post);
  ADD_METHOD_TO(VideoController::getJob, "/v1/videos/generations/{1}",
                drogon::Get);
  ADD_METHOD_TO(VideoController::listJobs, "/v1/videos/jobs", drogon::Get);
  ADD_METHOD_TO(VideoController::download,
                "/v1/videos/generations/{1}/download", drogon::Get);
  ADD_METHOD_TO(VideoController::cancelJob, "/v1/videos/generations/{1}/cancel",
                drogon::Post);
  ADD_METHOD_TO(VideoController::deleteJob, "/v1/videos/generations/{1}",
                drogon::Delete);
  METHOD_LIST_END

  VideoController();
  ~VideoController();

  void generate(const drogon::HttpRequestPtr& req,
                std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateI2V(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateI2VUpload(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateRef2va(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void getJob(const drogon::HttpRequestPtr& req,
              std::function<void(const drogon::HttpResponsePtr&)>&& callback,
              std::string jobId);
  void listJobs(const drogon::HttpRequestPtr& req,
                std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void download(const drogon::HttpRequestPtr& req,
                std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                std::string jobId);
  void cancelJob(const drogon::HttpRequestPtr& req,
                 std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                 std::string jobId);
  void deleteJob(const drogon::HttpRequestPtr& req,
                 std::function<void(const drogon::HttpResponsePtr&)>&& callback,
                 std::string jobId);

 private:
  /** The shared submit path of the four generation routes. `prepared` is a
   *  body built by the caller (the upload route); null = the JSON body. */
  void handle(const drogon::HttpRequestPtr& req,
              std::function<void(const drogon::HttpResponsePtr&)>&& callback,
              domain::video::VideoRoute route, const Json::Value* prepared);

  /** The rest of a generation request once it has passed the checks: sync or
   *  async submit and the answer. */
  void submit(const drogon::HttpRequestPtr& req,
              std::function<void(const drogon::HttpResponsePtr&)>&& callback,
              const Json::Value& body, domain::VideoGenerateRequest request);

  std::shared_ptr<services::VideoService> service;
  domain::video::VideoDeployment deployment_ =
      domain::video::servedVideoDeployment();
  std::atomic<uint64_t> requestCounter{0};
};

}  // namespace tt::api
