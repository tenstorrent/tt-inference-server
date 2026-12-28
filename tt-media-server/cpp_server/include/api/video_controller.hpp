// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#pragma once

#include <drogon/HttpController.h>
#include <json/json.h>

#include <atomic>
#include <memory>
#include <optional>

#include "domain/video/ltx_generations.hpp"
#include "domain/video/video_deployment.hpp"
#include "domain/video/wan_generations.hpp"
#include "services/video_service.hpp"

namespace tt::api {

/** Text-to-video controller. Both Python modes are live on this process.
 *
 * Async (`USE_ASYNC_VIDEO` unset or true, or `?async=true`): POST returns 202
 * and a job id. The client polls GET /generations/{id}, then downloads the mp4.
 * Sync (`USE_ASYNC_VIDEO=false` or `?async=false`): POST stays open and the
 * body is the mp4 file, same as Python `FileResponse`. The file also stays on
 * disk. Image-to-video and Ref2VA come in on their own routes
 * (`/generations/i2v`, `/generations/i2v/upload`, `/generations/ref2va`), as in
 * Python: `/generations` is text-only.
 * SyncAdvice 404s these routes unless MODEL_SERVICE is video. */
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
  ADD_METHOD_TO(VideoController::getJob, "/v1/videos/generations/{job_id}",
                drogon::Get);
  ADD_METHOD_TO(VideoController::listJobs, "/v1/videos/jobs", drogon::Get);
  ADD_METHOD_TO(VideoController::download,
                "/v1/videos/generations/{job_id}/download", drogon::Get);
  ADD_METHOD_TO(VideoController::cancelJob,
                "/v1/videos/generations/{job_id}/cancel", drogon::Post);
  ADD_METHOD_TO(VideoController::deleteJob, "/v1/videos/generations/{job_id}",
                drogon::Delete);
  // The generations API of the Python server, for Wan2.2 I2V: the same jobs
  // under /v1/jobs. Served only when the deployment is I2V (404 otherwise).
  ADD_METHOD_TO(VideoController::generateWanI2V,
                "/v1/generations/wan-ai/wan2.2-i2v-a14b", drogon::Post);
  // MiniMax-H3 Ref2VA, served only by a Ref2VA deployment (404 otherwise).
  ADD_METHOD_TO(VideoController::generateMiniMaxRef2vaLightx2v,
                "/v1/generations/lightx2v/minimax-h3-ref2va-lightx2v",
                drogon::Post);
  ADD_METHOD_TO(VideoController::generateMiniMaxRef2va,
                "/v1/generations/minimaxai/minimax-h3-ref2va", drogon::Post);
  ADD_METHOD_TO(VideoController::generateMiniMaxRef2vaHyperflow,
                "/v1/generations/videorebirthai/minimax-h3-ref2va-hyperflow",
                drogon::Post);
  ADD_METHOD_TO(VideoController::generateMiniMaxRef2vaFastH3Omni,
                "/v1/generations/fastvideo/minimax-h3-ref2va-fasth3-omni",
                drogon::Post);
  // MiniMax-H3 from text alone, served only by the FastH3 runner.
  ADD_METHOD_TO(VideoController::generateMiniMaxT2vaFastH3,
                "/v1/generations/fastvideo/minimax-h3-t2va-fasth3",
                drogon::Post);
  ADD_METHOD_TO(VideoController::listGenerationsJobs, "/v1/jobs", drogon::Get);
  // MiniMax-H3 FL2VA, served only by a FL2VA deployment (404 otherwise).
  ADD_METHOD_TO(VideoController::generateMiniMaxFl2vaLightx2v,
                "/v1/generations/lightx2v/minimax-h3-fl2va-lightx2v",
                drogon::Post);
  ADD_METHOD_TO(VideoController::generateMiniMaxFl2va,
                "/v1/generations/minimaxai/minimax-h3-fl2va", drogon::Post);
  ADD_METHOD_TO(VideoController::generateMiniMaxFl2vaHyperflow,
                "/v1/generations/videorebirthai/minimax-h3-fl2va-hyperflow",
                drogon::Post);
  // LTX-2.3 distilled, served only by an LTX deployment (404 otherwise).
  ADD_METHOD_TO(VideoController::generateLtx,
                "/v1/generations/lightricks/ltx-2.3-fast", drogon::Post);
  ADD_METHOD_TO(VideoController::getGenerationsJob, "/v1/jobs/{job_id}",
                drogon::Get);
  ADD_METHOD_TO(VideoController::generationsContent,
                "/v1/jobs/{job_id}/content/{index}", drogon::Get);
  ADD_METHOD_TO(VideoController::cancelGenerationsJob,
                "/v1/jobs/{job_id}/cancel", drogon::Post);
  ADD_METHOD_TO(VideoController::deleteGenerationsJob, "/v1/jobs/{job_id}",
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
  void generateWanI2V(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateMiniMaxRef2va(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateMiniMaxRef2vaLightx2v(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateMiniMaxRef2vaHyperflow(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateMiniMaxRef2vaFastH3Omni(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateMiniMaxT2vaFastH3(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void listGenerationsJobs(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateMiniMaxFl2va(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateMiniMaxFl2vaLightx2v(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateMiniMaxFl2vaHyperflow(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void generateLtx(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback);
  void getGenerationsJob(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback,
      std::string jobId);
  void generationsContent(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback,
      std::string jobId, std::string index);
  void cancelGenerationsJob(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback,
      std::string jobId);
  void deleteGenerationsJob(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback,
      std::string jobId);

 private:
  /** The shared submit path of the four generation routes. `prepared` is a
   *  body built by the caller (the upload route); null = the JSON body. */
  void handle(const drogon::HttpRequestPtr& req,
              std::function<void(const drogon::HttpResponsePtr&)>&& callback,
              domain::video::VideoRoute route, const Json::Value* prepared,
              std::function<Json::Value(const Json::Value&)> shapeJob = {});

  /** False (and the 404 sent) when this deployment does not serve the
   *  generations API: Wan2.2 I2V, MiniMax-H3 Ref2VA or FL2VA, or LTX-2.3
   *  distilled, or, with `required`, that one deployment (the submit routes of
   *  one model). */
  bool servesGenerations(
      const std::function<void(const drogon::HttpResponsePtr&)>& callback,
      std::optional<domain::video::VideoDeployment> required =
          std::nullopt) const;

  /** The Ref2VA generations submit of the model named in the URL; 404 when
   *  the deployment serves another Ref2VA model. */
  void submitMiniMaxRef2va(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback,
      const std::string& urlModelId);

  /** The FL2VA twin of submitMiniMaxRef2va. */
  void submitMiniMaxFl2va(
      const drogon::HttpRequestPtr& req,
      std::function<void(const drogon::HttpResponsePtr&)>&& callback,
      const std::string& urlModelId);

  /** A video job record as the generations `Job` of the served model. */
  Json::Value shapeGenerationsJob(const Json::Value& job) const;

  /** The rest of a generation request once it has passed the checks: sync or
   *  async submit and the answer. */
  void submit(const drogon::HttpRequestPtr& req,
              std::function<void(const drogon::HttpResponsePtr&)>&& callback,
              const Json::Value& body, domain::VideoGenerateRequest request,
              std::function<Json::Value(const Json::Value&)> shapeJob = {});

  std::shared_ptr<services::VideoService> service;
  domain::video::VideoDeployment deployment_ =
      domain::video::servedVideoDeployment();
  // LTX is a text deployment like Wan2.2 T2V, but only it has a generations
  // route.
  bool ltxDeployment = domain::video::servesLtx();
  // Of the I2V runners only Wan2.2 I2V A14B has a generations route.
  bool wanGenerationsDeployment = domain::video::servesWanGenerations();
  std::atomic<uint64_t> requestCounter{0};
};

}  // namespace tt::api
