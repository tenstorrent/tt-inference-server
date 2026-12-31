// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

#include "api/video_controller.hpp"

#include <drogon/MultiPart.h>
#include <json/json.h>
#include <trantor/net/TcpConnection.h>
#include <trantor/utils/ConcurrentTaskQueue.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <functional>
#include <future>
#include <iomanip>
#include <memory>
#include <optional>
#include <sstream>
#include <vector>

#include "config/settings.hpp"
#include "domain/video/generations_request.hpp"
#include "domain/video/ltx_generations.hpp"
#include "domain/video/minimax_generations.hpp"
#include "domain/video/video_deployment.hpp"
#include "domain/video/video_media.hpp"
#include "domain/video/video_mode.hpp"
#include "domain/video/wan_generations.hpp"
#include "domain/video_generate_request.hpp"
#include "runtime/dit/dit_models.hpp"
#include "services/service_container.hpp"
#include "utils/http_range.hpp"
#include "utils/id_generator.hpp"
#include "utils/image_codec.hpp"
#include "utils/logger.hpp"
#include "utils/media_url_downloader.hpp"
#include "utils/media_url_policy.hpp"

namespace tt::api {

namespace {

using Callback = std::function<void(const drogon::HttpResponsePtr&)>;

drogon::HttpResponsePtr jsonBody(const Json::Value& value,
                                 drogon::HttpStatusCode status) {
  auto resp = drogon::HttpResponse::newHttpJsonResponse(value);
  resp->setStatusCode(status);
  return resp;
}

// Python FastAPI puts the message in `detail`. The OpenAI `error` object this
// server already returns stays after it.
drogon::HttpResponsePtr videoError(drogon::HttpStatusCode status,
                                   const std::string& message,
                                   const std::string& type) {
  Json::Value body;
  body["detail"] = message;
  body["error"]["message"] = message;
  body["error"]["type"] = type;
  body["error"]["param"] = Json::nullValue;
  body["error"]["code"] = Json::nullValue;
  return jsonBody(body, status);
}

std::string generationTimeHeader(double seconds) {
  std::ostringstream out;
  out << std::fixed << std::setprecision(2) << seconds;
  return out.str();
}

// Same shape as Python's synchronous FileResponse: the body is the mp4, the
// filename is video_<task_id>.mp4, and X-Generation-Time carries the seconds.
// A synchronous request has no job record, so nothing would ever delete its
// file: the bytes are read into the response and the file is discarded here
// (also when the client has already gone away).
drogon::HttpResponsePtr syncFileResponse(
    const domain::video::VideoResponse& response,
    const std::function<void(const std::string&)>& discard) {
  namespace fs = std::filesystem;
  std::error_code ec;
  if (response.videoPath.empty()) {
    return videoError(drogon::k500InternalServerError,
                      "Video generation failed: invalid file path returned",
                      "server_error");
  }
  if (!fs::is_regular_file(response.videoPath, ec)) {
    return videoError(
        drogon::k500InternalServerError,
        "Video generation failed: file not found at " + response.videoPath,
        "server_error");
  }
  const auto size = fs::file_size(response.videoPath, ec);
  if (ec || size == 0) {
    discard(response.videoPath);
    return videoError(drogon::k500InternalServerError,
                      "Video generation failed: empty file generated",
                      "server_error");
  }
  const std::string filename =
      "video_" + std::to_string(response.task_id) + ".mp4";
  std::string bytes(static_cast<size_t>(size), '\0');
  {
    std::ifstream in(response.videoPath, std::ios::binary);
    if (!in.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) {
      discard(response.videoPath);
      return videoError(
          drogon::k500InternalServerError,
          "Video generation failed: cannot read " + response.videoPath,
          "server_error");
    }
  }
  discard(response.videoPath);
  auto resp = drogon::HttpResponse::newHttpResponse();
  resp->setBody(std::move(bytes));
  resp->setContentTypeCodeAndCustomString(drogon::CT_CUSTOM, "video/mp4");
  resp->addHeader("Content-Disposition", "attachment; filename=" + filename);
  resp->addHeader("X-Generation-Time",
                  generationTimeHeader(response.generationTimeSeconds));
  return resp;
}

void jobNotFound(const Callback& callback) {
  callback(videoError(drogon::k404NotFound, "Video job not found",
                      "invalid_request_error"));
}

}  // namespace

VideoController::VideoController() {
  if (!tt::config::isVideoService()) {
    return;
  }
  service = std::dynamic_pointer_cast<tt::services::VideoService>(
      tt::services::ServiceContainer::instance().getService(
          tt::config::ModelService::VIDEO));
  if (!service) {
    throw std::runtime_error(
        "[VideoController] Video service not found in container. "
        "Ensure initializeServices() is called before Drogon starts.");
  }
  TT_LOG_INFO("[VideoController] Initialized");
}

VideoController::~VideoController() = default;

void VideoController::generate(const drogon::HttpRequestPtr& req,
                               Callback&& callback) {
  handle(req, std::move(callback), domain::video::VideoRoute::Text, nullptr);
}

void VideoController::generateI2V(const drogon::HttpRequestPtr& req,
                                  Callback&& callback) {
  handle(req, std::move(callback), domain::video::VideoRoute::I2V, nullptr);
}

void VideoController::generateRef2va(const drogon::HttpRequestPtr& req,
                                     Callback&& callback) {
  handle(req, std::move(callback), domain::video::VideoRoute::Ref2va, nullptr);
}

namespace {

/** "png", "jpeg" or "webp" from the magic bytes; empty for anything else. */
std::string imageFormat(const std::string& content) {
  auto at = [&](size_t i) { return static_cast<uint8_t>(content[i]); };
  if (content.size() >= 8 && at(0) == 0x89 && content.compare(1, 3, "PNG") == 0)
    return "png";
  if (content.size() >= 3 && at(0) == 0xFF && at(1) == 0xD8 && at(2) == 0xFF)
    return "jpeg";
  if (content.size() >= 12 && content.compare(0, 4, "RIFF") == 0 &&
      content.compare(8, 4, "WEBP") == 0)
    return "webp";
  return "";
}

/** A refused request. The 4xx statuses are Python's. */
drogon::HttpResponsePtr refusal(int status, const std::string& message) {
  const auto code = static_cast<drogon::HttpStatusCode>(status);
  return videoError(code, message,
                    status >= 500 ? "server_error" : "invalid_request_error");
}

/** A generations request refused with pydantic's ValidationError list. */
drogon::HttpResponsePtr validationRefusal(const Json::Value& detail) {
  Json::Value body;
  body["detail"] = detail;
  return jsonBody(body, drogon::k422UnprocessableEntity);
}

/** A refused media check. On a generations route (`generations` is its
 *  translated body) a 422 is a ValidationError at the field it is about, as
 *  Python's `_load_media` reports it; a 400 (URL policy) or 413 (size) keeps
 *  its string `detail`. */
drogon::HttpResponsePtr mediaRefusal(int status, const std::string& message,
                                     const Json::Value* generations) {
  if (status != 422 || generations == nullptr) return refusal(status, message);
  return validationRefusal(
      domain::video::mediaErrorDetail(message, *generations));
}

namespace mu = tt::utils::media_url;

/** The (width, height) sizes the served Wan2.2 I2V runner builds on the mesh
 *  MODEL_RUNNER and DEVICE give it, read once. */
const std::vector<std::pair<int, int>>& servedWanI2VSizes() {
  // A throwing static initializer is retried on the next request.
  try {
    static const std::vector<std::pair<int, int>> sizes = [] {
      const auto config = tt::dit::RunnerConfig::fromEnv();
      return tt::dit::wan22I2VServedSizes(
          tt::dit::createModel(config)->mesh(),
          tt::dit::isBlackholeDevice(config.device));
    }();
    return sizes;
  } catch (const std::exception& e) {
    TT_LOG_WARN(
        "[VideoController] Wan2.2 I2V sizes unknown ({}); serving {}x{}",
        e.what(), domain::video::kWanDefaultSizes.front().first,
        domain::video::kWanDefaultSizes.front().second);
    return domain::video::kWanDefaultSizes;
  }
}

/** The URL policy of this deployment, read once from the environment (see
 *  utils/media_url_policy.hpp). With no MEDIA_URL_ALLOWED_DOMAINS every URL is
 *  refused with 400, as on the Python server. */
const mu::Config& mediaUrlConfig() {
  static const mu::Config config = [] {
    mu::Config c;
    try {
      c = mu::Config::fromEnv();
    } catch (const std::exception& e) {
      TT_LOG_ERROR("[VideoController] {}; media URLs are refused", e.what());
      c.enabled = false;
    }
    if (c.allowPublicHosts) {
      TT_LOG_WARN(
          "[VideoController] MEDIA_URL_ALLOW_PUBLIC_HOSTS is not supported by "
          "this server and is ignored: only MEDIA_URL_ALLOWED_DOMAINS decides");
    }
    return c;
  }();
  return config;
}

/** One media field that holds a URL: the node to fix up and the cap of the
 *  base64 it turns into. */
struct UrlSlot {
  Json::Value* node;
  bool imagePrompt;  // image_prompts[].image, else references.*[].url
  size_t capChars;
  std::string url;
  std::string kind;  // "image", "video" or "audio"
};

std::vector<UrlSlot> urlSlots(domain::VideoGenerateRequest& request) {
  namespace dv = domain::video;
  std::vector<UrlSlot> slots;
  if (request.imagePrompts) {
    for (auto& entry : *request.imagePrompts) {
      if (entry["image"].isString() &&
          dv::isMediaUrl(entry["image"].asString())) {
        slots.push_back({&entry, true, dv::kMaxBase64ImageLen,
                         entry["image"].asString(), "image"});
      }
    }
  }
  if (request.references) {
    struct Group {
      const char* key;
      size_t cap;
      const char* kind;
    };
    for (const Group& group :
         {Group{"images", dv::kMaxBase64ImageLen, "image"},
          Group{"videos", dv::kMaxBase64VideoLen, "video"},
          Group{"audios", dv::kMaxBase64AudioLen, "audio"}}) {
      for (auto& source : (*request.references)[group.key]) {
        if (source.isMember("url")) {
          slots.push_back({&source, false, group.cap, source["url"].asString(),
                           group.kind});
        }
      }
    }
  }
  return slots;
}

/** Base64 characters the request carries in its body (URLs are not in it). */
size_t inlineMediaChars(const domain::VideoGenerateRequest& request) {
  namespace dv = domain::video;
  size_t total = 0;
  if (request.imagePrompts) {
    for (const auto& entry : *request.imagePrompts) {
      const std::string image = entry["image"].asString();
      if (!dv::isMediaUrl(image)) total += image.size();
    }
  }
  if (request.references) {
    for (const char* kind : {"images", "videos", "audios"}) {
      for (const auto& source : (*request.references)[kind]) {
        if (source.isMember("b64")) total += source["b64"].asString().size();
      }
    }
  }
  return total;
}

/** Downloads every URL of the request and puts its base64 in its place, so the
 *  runner and the checks see what an inline request would have carried
 *  (Python's `_resolve_image_prompt_urls` / `_resolve_media_source_urls`).
 *  All the URLs of one request share one time budget. Throws MediaUrlError or
 *  MediaRequestError. */
void resolveMediaUrls(domain::VideoGenerateRequest& request) {
  const mu::Config& config = mediaUrlConfig();
  const auto deadline =
      std::chrono::steady_clock::now() +
      std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(config.timeoutSeconds));
  for (const UrlSlot& slot : urlSlots(request)) {
    const std::string bytes =
        mu::downloadMediaUrl(slot.url, slot.kind, config, deadline);
    const std::string encoded = tt::utils::image_codec::base64Encode(
        reinterpret_cast<const uint8_t*>(bytes.data()), bytes.size());
    if (encoded.size() > slot.capChars) {
      throw domain::video::MediaRequestError(
          413, "Downloaded media base64-encodes to " +
                   std::to_string(encoded.size()) + " chars, over the " +
                   std::to_string(slot.capChars) + "-char cap");
    }
    if (slot.imagePrompt) {
      (*slot.node)["image"] = encoded;
    } else {
      slot.node->removeMember("url");
      (*slot.node)["b64"] = encoded;
    }
  }
}

/** Four threads for the ffprobe runs of the media checks. */
trantor::ConcurrentTaskQueue& mediaCheckQueue() {
  static trantor::ConcurrentTaskQueue queue(4, "video-media-check");
  return queue;
}

/** Four threads for the media downloads (a download can take minutes, so it
 *  does not share the threads of the quick ffprobe runs). */
trantor::ConcurrentTaskQueue& mediaDownloadQueue() {
  static trantor::ConcurrentTaskQueue queue(4, "video-media-download");
  return queue;
}

/** Requests running or waiting for the download threads, and for the media
 *  check threads. Past this a request is refused (429) instead of queued, so
 *  slow URLs or a flood of clip uploads cannot pile up requests (and their
 *  bodies) behind four threads. */
constexpr int MAX_PENDING_DOWNLOADS = 16;
constexpr int MAX_PENDING_MEDIA_CHECKS = 16;
std::atomic<int> pendingDownloads{0};
std::atomic<int> pendingMediaChecks{0};

/** Two threads that turn a finished sync video into its reply (read the mp4,
 *  delete it), so the runner's thread is free for the next video at once. */
trantor::ConcurrentTaskQueue& syncReplyQueue() {
  static trantor::ConcurrentTaskQueue queue(2, "video-sync-reply");
  return queue;
}

/** True once the client of `req` has disconnected; callable from any thread.
 *  A connection's state may only be read on its own event loop, so this asks
 *  that loop. The wait is short because the runner's thread asks before each
 *  sync video: a busy loop must not idle the device. No answer in time counts
 *  as still connected. */
constexpr std::chrono::milliseconds CLIENT_GONE_WAIT{50};
std::function<bool()> clientGoneCheck(const drogon::HttpRequestPtr& req) {
  std::weak_ptr<trantor::TcpConnection> weak = req->getConnectionPtr();
  return [weak]() {
    const auto conn = weak.lock();
    if (!conn) return true;
    auto answer = std::make_shared<std::promise<bool>>();
    auto future = answer->get_future();
    conn->getLoop()->runInLoop(
        [conn, answer] { answer->set_value(!conn->connected()); });
    if (future.wait_for(CLIENT_GONE_WAIT) != std::future_status::ready) {
      return false;
    }
    return future.get();
  };
}

}  // namespace

void VideoController::generateI2VUpload(const drogon::HttpRequestPtr& req,
                                        Callback&& callback) {
  namespace dv = domain::video;
  if (const auto no = dv::routeRefusal(dv::VideoRoute::I2V, deployment_)) {
    callback(refusal(422, *no));
    return;
  }
  drogon::MultiPartParser parser;
  if (parser.parse(req) != 0 || parser.getFiles().empty()) {
    callback(refusal(422,
                     "Request must be multipart/form-data with an "
                     "`image` file and a `prompt` field"));
    return;
  }
  const auto& params = parser.getParameters();
  const auto prompt = params.find("prompt");
  const drogon::HttpFile* image = nullptr;
  for (const auto& file : parser.getFiles()) {
    if (file.getItemName() == "image") image = &file;
  }
  if (prompt == params.end() || image == nullptr) {
    callback(refusal(422, "Fields `prompt` and `image` are required"));
    return;
  }
  const std::string_view content = image->fileContent();
  if (content.size() > dv::kMaxUploadBytes) {
    callback(refusal(413, "Image exceeds " +
                              std::to_string(dv::kMaxUploadBytes) +
                              "-byte upload cap"));
    return;
  }
  const std::string format = imageFormat(std::string(content.substr(0, 16)));
  if (format.empty()) {
    callback(refusal(415,
                     "Unsupported image content_type; allowed: "
                     "['image/jpeg', 'image/png', 'image/webp']"));
    return;
  }
  Json::Value body;
  body["prompt"] = prompt->second;
  Json::Value entry;
  entry["image"] = tt::utils::image_codec::base64Encode(
      reinterpret_cast<const uint8_t*>(content.data()), content.size());
  try {
    auto number = [&](const char* name) -> std::optional<long long> {
      const auto it = params.find(name);
      if (it == params.end() || it->second.empty()) return std::nullopt;
      return std::stoll(it->second);
    };
    entry["frame_pos"] =
        static_cast<Json::Int64>(number("frame_pos").value_or(0));
    body["image_prompts"].append(entry);
    body["num_inference_steps"] =
        static_cast<Json::Int64>(number("num_inference_steps").value_or(12));
    if (const auto seed = number("seed")) {
      body["seed"] = static_cast<Json::Int64>(*seed);
    }
  } catch (const std::exception&) {
    callback(refusal(422,
                     "frame_pos, num_inference_steps and seed must be "
                     "integers"));
    return;
  }
  const auto negative = params.find("negative_prompt");
  if (negative != params.end() && !negative->second.empty()) {
    body["negative_prompt"] = negative->second;
  }
  handle(req, std::move(callback), dv::VideoRoute::I2V, &body);
}

void VideoController::handle(
    const drogon::HttpRequestPtr& req, Callback&& callback,
    domain::video::VideoRoute route, const Json::Value* prepared,
    std::function<Json::Value(const Json::Value&)> shapeJob) {
  namespace dv = domain::video;
  // The deployment decides which route it serves (422, Python's wording).
  if (const auto no = dv::routeRefusal(route, deployment_)) {
    callback(refusal(422, *no));
    return;
  }
  Json::Value body;
  if (prepared != nullptr) {
    body = *prepared;
  } else {
    auto json = req->getJsonObject();
    if (!json || !json->isObject()) {
      // 422 like FastAPI/pydantic for every malformed or invalid body; valid
      // JSON that is not an object (`[]`, `123`) would make the member calls
      // below throw.
      callback(videoError(drogon::k422UnprocessableEntity, "Invalid JSON body",
                          "invalid_request_error"));
      return;
    }
    body = *json;
  }
  if (!service->isModelReady()) {
    auto resp = videoError(
        drogon::k503ServiceUnavailable,
        "Model is still warming up. Poll /tt-liveness for model_ready=true.",
        "service_unavailable");
    resp->addHeader("Retry-After", "30");
    callback(resp);
    return;
  }

  // The mp4 is written only after the whole generation: refuse now instead of
  // spending a full run on a job that cannot save its result.
  if (const std::string dirError = service->outputDirError();
      !dirError.empty()) {
    TT_LOG_ERROR("[VideoController] generations refused: {}", dirError);
    callback(videoError(drogon::k503ServiceUnavailable,
                        "Video output directory is not writable: " + dirError,
                        "service_unavailable"));
    return;
  }

  // Each route reads only its own media field, like the Python request
  // classes: `/generations` ignores image_prompts and references, `/i2v` needs
  // image_prompts and ignores references, `/ref2va` the other way round.
  Json::Value shaped = body;
  if (route != dv::VideoRoute::I2V) shaped.removeMember("image_prompts");
  if (route != dv::VideoRoute::Ref2va) shaped.removeMember("references");
  const char* required = route == dv::VideoRoute::I2V      ? "image_prompts"
                         : route == dv::VideoRoute::Ref2va ? "references"
                                                           : nullptr;
  if (required != nullptr &&
      (!shaped.isMember(required) || shaped[required].isNull())) {
    callback(refusal(422, std::string("Missing required field: ") + required));
    return;
  }

  const Json::Value* generations = shapeJob ? &body : nullptr;
  std::optional<domain::VideoGenerateRequest> request;
  try {
    request = domain::VideoGenerateRequest::fromJson(
        shaped, tt::utils::TaskIDGenerator::generate());
  } catch (const std::exception& e) {
    callback(mediaRefusal(422, e.what(), generations));
    return;
  }

  // URL media (allowed domains only): every URL is checked against the policy
  // now, without any network, so a refused one answers at once; the downloads
  // and the checks then run on a helper thread, like the clip probes.
  const bool hasUrls = !urlSlots(*request).empty();
  if (hasUrls) {
    try {
      for (const UrlSlot& slot : urlSlots(*request)) {
        mu::checkPolicy(slot.url, mediaUrlConfig());
      }
    } catch (const mu::MediaUrlError& e) {
      callback(refusal(e.status(), e.what()));
      return;
    }
  }
  // The media checks read the image headers and run ffprobe on each video and
  // audio clip (tens of milliseconds each). A request with clips is checked on
  // a helper thread, so the HTTP thread keeps answering other requests; the
  // answer is sent from there (the sync path already answers from another
  // thread). Requests with images only are cheap and stay inline.
  const bool hasClips =
      request->references && ((*request->references)["videos"].size() +
                                  (*request->references)["audios"].size() >
                              0);
  if (!hasClips && !hasUrls) {
    try {
      const auto keyframes = dv::checkRequestMedia(*request, deployment_);
      if (generations && !keyframes.empty()) {
        request->keyframeSize = keyframes.front();
      }
    } catch (const dv::MediaRequestError& e) {
      callback(mediaRefusal(e.status(), e.what(), generations));
      return;
    } catch (const std::exception& e) {
      callback(mediaRefusal(422, e.what(), generations));
      return;
    }
    submit(req, std::move(callback), body, std::move(*request), shapeJob);
    return;
  }
  struct Pending {
    Callback callback;
    domain::VideoGenerateRequest request;
  };
  auto pending = std::make_shared<Pending>(
      Pending{std::move(callback), std::move(*request)});
  std::atomic<int>& queued = hasUrls ? pendingDownloads : pendingMediaChecks;
  const int maxQueued =
      hasUrls ? MAX_PENDING_DOWNLOADS : MAX_PENDING_MEDIA_CHECKS;
  if (queued.fetch_add(1) >= maxQueued) {
    queued.fetch_sub(1);
    pending->callback(refusal(
        429, hasUrls ? "Too many media URL downloads in progress; retry later"
                     : "Too many media checks in progress; retry later"));
    return;
  }
  auto work = [this, req, body, pending, hasUrls, shapeJob, &queued]() {
    struct Release {
      std::atomic<int>& counter;
      ~Release() { counter.fetch_sub(1); }
    } release{queued};
    try {
      std::optional<size_t> inlineChars;
      if (hasUrls) {
        // What was inline, counted before the downloads fill the URL fields.
        inlineChars = inlineMediaChars(pending->request);
        resolveMediaUrls(pending->request);
      }
      const auto keyframes =
          dv::checkRequestMedia(pending->request, deployment_, inlineChars);
      if (shapeJob && !keyframes.empty()) {
        pending->request.keyframeSize = keyframes.front();
      }
    } catch (const mu::MediaUrlError& e) {
      pending->callback(
          mediaRefusal(e.status(), e.what(), shapeJob ? &body : nullptr));
      return;
    } catch (const dv::MediaRequestError& e) {
      pending->callback(
          mediaRefusal(e.status(), e.what(), shapeJob ? &body : nullptr));
      return;
    } catch (const std::exception& e) {
      pending->callback(
          mediaRefusal(422, e.what(), shapeJob ? &body : nullptr));
      return;
    }
    submit(req, std::move(pending->callback), body, std::move(pending->request),
           shapeJob);
  };
  (hasUrls ? mediaDownloadQueue() : mediaCheckQueue())
      .runTaskInQueue(std::move(work));
}

void VideoController::submit(
    const drogon::HttpRequestPtr& req, Callback&& callback,
    const Json::Value& body, domain::VideoGenerateRequest request,
    std::function<Json::Value(const Json::Value&)> shapeJob) {
  const uint64_t reqNum = requestCounter.fetch_add(1);
  bool asyncMode = true;
  try {
    asyncMode = tt::domain::video::videoRequestIsAsync(
        req->getParameter("async"), body);
  } catch (const std::invalid_argument& e) {
    callback(videoError(drogon::k422UnprocessableEntity, e.what(),
                        "invalid_request_error"));
    return;
  }
  // shapeJob only runs on the job response, so a shaped route is always async
  // whatever ?async says.
  if (shapeJob) asyncMode = true;
  if (!asyncMode) {
    TT_LOG_INFO("[VideoController] generations req={} sync", reqNum);
    auto callbackPtr = std::make_shared<Callback>(std::move(callback));
    auto clientGone = clientGoneCheck(req);
    // Runs on the runner's thread (in-process) or the result reader's: the
    // reply is built on syncReplyQueue() instead.
    auto reply = [callbackPtr, svc = service, clientGone,
                  reqNum](const domain::video::VideoResponse& response) {
      if (response.error == tt::services::SYNC_CLIENT_GONE_ERROR) {
        TT_LOG_INFO(
            "[VideoController] generations req={} sync: client gone, "
            "video skipped",
            reqNum);
        (*callbackPtr)(videoError(drogon::k408RequestTimeout, response.error,
                                  "invalid_request_error"));
        return;
      }
      if (response.error.empty() && clientGone()) {
        TT_LOG_INFO(
            "[VideoController] generations req={} sync: client gone "
            "while the video ran, mp4 discarded",
            reqNum);
        if (svc->isResultPathAllowed(response.videoPath)) {
          svc->discardSyncResult(response.videoPath);
        }
        (*callbackPtr)(videoError(drogon::k408RequestTimeout,
                                  "client disconnected",
                                  "invalid_request_error"));
        return;
      }
      if (!response.error.empty()) {
        (*callbackPtr)(videoError(drogon::k500InternalServerError,
                                  response.error, "server_error"));
        return;
      }
      // The same rule as a job's result: only a file inside the output
      // directory is served. A path outside it is not ours to read or
      // delete, so it is refused and left alone.
      if (!svc->isResultPathAllowed(response.videoPath)) {
        TT_LOG_ERROR(
            "[VideoController] sync task {}: result '{}' is outside the "
            "output dir",
            response.task_id, response.videoPath);
        (*callbackPtr)(
            videoError(drogon::k500InternalServerError,
                       "Video generation failed: result file is outside the "
                       "output directory",
                       "server_error"));
        return;
      }
      (*callbackPtr)(syncFileResponse(response, [svc](const std::string& path) {
        svc->discardSyncResult(path);
      }));
    };
    try {
      service->submitRequestAsync(
          std::move(request),
          [reply, callbackPtr, reqNum](domain::video::VideoResponse response) {
            syncReplyQueue().runTaskInQueue([reply, callbackPtr, reqNum,
                                             response = std::move(response)] {
              // An exception that left this thread would end the server.
              try {
                reply(response);
              } catch (const std::exception& e) {
                TT_LOG_ERROR(
                    "[VideoController] generations req={} sync reply threw: {}",
                    reqNum, e.what());
                (*callbackPtr)(videoError(drogon::k500InternalServerError,
                                          "Video generation failed",
                                          "server_error"));
              }
            });
          },
          clientGone);
    } catch (const tt::services::QueueFullException& e) {
      auto resp = videoError(drogon::k429TooManyRequests, e.what(),
                             "rate_limit_exceeded");
      resp->addHeader("Retry-After", "60");
      (*callbackPtr)(resp);
    } catch (const std::exception& e) {
      TT_LOG_ERROR("[VideoController] generations req={} sync threw: {}",
                   reqNum, e.what());
      (*callbackPtr)(videoError(drogon::k500InternalServerError, e.what(),
                                "server_error"));
    }
    return;
  }

  try {
    auto job = service->createJob(std::move(request));
    TT_LOG_INFO("[VideoController] generations req={} job={} queued", reqNum,
                job["id"].asString());
    callback(jsonBody(shapeJob ? shapeJob(job) : job, drogon::k202Accepted));
  } catch (const tt::services::QueueFullException& e) {
    auto resp = videoError(drogon::k429TooManyRequests, e.what(),
                           "rate_limit_exceeded");
    resp->addHeader("Retry-After", "60");
    callback(resp);
  } catch (const tt::services::MaxJobsReachedException& e) {
    auto resp = videoError(drogon::k503ServiceUnavailable, e.what(),
                           "service_unavailable");
    resp->addHeader("Retry-After", "60");
    callback(resp);
  } catch (const std::exception& e) {
    TT_LOG_ERROR("[VideoController] generations req={} threw: {}", reqNum,
                 e.what());
    callback(
        videoError(drogon::k500InternalServerError, e.what(), "server_error"));
  }
}

void VideoController::getJob(const drogon::HttpRequestPtr& /*req*/,
                             Callback&& callback, std::string jobId) {
  auto id = service->resolveJobId(jobId);
  auto job = id ? service->getJob(*id) : std::nullopt;
  if (!job) return jobNotFound(callback);
  callback(jsonBody(*job, drogon::k200OK));
}

void VideoController::listJobs(const drogon::HttpRequestPtr& /*req*/,
                               Callback&& callback) {
  callback(jsonBody(service->listJobs(), drogon::k200OK));
}

void VideoController::download(const drogon::HttpRequestPtr& req,
                               Callback&& callback, std::string jobId) {
  auto id = service->resolveJobId(jobId);
  auto job = id ? service->getJob(*id) : std::nullopt;
  if (!job) return jobNotFound(callback);  // no such job: 404

  // The job exists but has nothing to download yet (or ever): 409 with the
  // status, so a client knows to keep polling instead of giving up. Python
  // answers 404 for this case too.
  const std::string status = (*job)["status"].asString();
  if (status != "completed") {
    callback(videoError(drogon::k409Conflict,
                        "Video job is not completed (status: " + status + ")",
                        "invalid_request_error"));
    return;
  }

  auto path = service->jobResultPath(*id);
  std::error_code ec;
  if (!path || !std::filesystem::is_regular_file(*path, ec)) {
    callback(videoError(drogon::k404NotFound, "Video content not available",
                        "invalid_request_error"));
    return;
  }

  // The mp4 is already faststart (the worker remuxes it once, when the video
  // is finished), so it is streamed from disk. A single `Range` is honoured
  // (206 + Content-Range) so players can seek; other forms are ignored and
  // the whole file is sent.
  const std::string filename = std::filesystem::path(*path).filename().string();
  const uint64_t size = std::filesystem::file_size(*path, ec);
  if (ec) {
    // The file went away between the check above and now (eviction, DELETE).
    callback(videoError(drogon::k404NotFound, "Video content not available",
                        "invalid_request_error"));
    return;
  }
  const auto range =
      tt::utils::parseByteRange(req->getHeader("range"), ec ? 0 : size);

  drogon::HttpResponsePtr resp;
  switch (range.kind) {
    case tt::utils::ByteRange::Kind::Unsatisfiable:
      resp = videoError(drogon::k416RequestedRangeNotSatisfiable,
                        "Requested range not satisfiable",
                        "invalid_request_error");
      resp->addHeader("Content-Range", "bytes */" + std::to_string(size));
      break;
    case tt::utils::ByteRange::Kind::Partial:
      resp = drogon::HttpResponse::newFileResponse(
          *path, static_cast<size_t>(range.offset),
          static_cast<size_t>(range.length), true, filename, drogon::CT_CUSTOM,
          "video/mp4");
      resp->setStatusCode(drogon::k206PartialContent);
      break;
    case tt::utils::ByteRange::Kind::None:
      resp = drogon::HttpResponse::newFileResponse(
          *path, filename, drogon::CT_CUSTOM, "video/mp4");
      break;
  }
  resp->addHeader("Accept-Ranges", "bytes");
  callback(resp);
}

void VideoController::cancelJob(const drogon::HttpRequestPtr& /*req*/,
                                Callback&& callback, std::string jobId) {
  auto id = service->resolveJobId(jobId);
  auto job = id ? service->cancelJob(*id) : std::nullopt;
  if (!job) return jobNotFound(callback);
  callback(jsonBody(*job, drogon::k200OK));
}

void VideoController::deleteJob(const drogon::HttpRequestPtr& /*req*/,
                                Callback&& callback, std::string jobId) {
  auto id = service->resolveJobId(jobId);
  try {
    if (!id || !service->deleteJob(*id)) return jobNotFound(callback);
  } catch (const tt::services::JobStillActiveException& e) {
    callback(
        videoError(drogon::k409Conflict, e.what(), "invalid_request_error"));
    return;
  }
  Json::Value body;
  body["id"] = jobId;
  body["object"] = "video";
  body["deleted"] = true;
  callback(jsonBody(body, drogon::k200OK));
}

bool VideoController::servesGenerations(
    const Callback& callback,
    std::optional<domain::video::VideoDeployment> required) const {
  const bool serves = wanGenerationsDeployment ||
                      deployment_ == domain::video::VideoDeployment::Ref2va ||
                      deployment_ == domain::video::VideoDeployment::Fl2va ||
                      deployment_ == domain::video::VideoDeployment::H3Text ||
                      ltxDeployment;
  if (serves && (!required || *required == deployment_) && service) {
    return true;
  }
  callback(videoError(drogon::k404NotFound,
                      "This deployment does not serve that model.",
                      "invalid_request_error"));
  return false;
}

Json::Value VideoController::shapeGenerationsJob(const Json::Value& job) const {
  std::string url;
  if (job["status"].asString() == "completed") {
    if (const auto id = service->resolveJobId(job["id"].asString())) {
      url = service->jobOutputUrl(*id).value_or("");
    }
  }
  if (ltxDeployment) {
    const auto retention = service->jobRetentionSeconds();
    return domain::video::ltxGenerationsJob(job, retention, url);
  }
  return domain::video::isMiniMaxH3(deployment_)
             ? domain::video::miniMaxGenerationsJob(
                   job, service->jobRetentionSeconds(), url)
             : domain::video::wanGenerationsJob(
                   job, service->jobRetentionSeconds(), url);
}

void VideoController::generateMiniMaxRef2va(const drogon::HttpRequestPtr& req,
                                            Callback&& callback) {
  submitMiniMaxRef2va(req, std::move(callback),
                      std::string(domain::video::kMiniMaxRef2vaModelId));
}

void VideoController::generateMiniMaxRef2vaLightx2v(
    const drogon::HttpRequestPtr& req, Callback&& callback) {
  submitMiniMaxRef2va(
      req, std::move(callback),
      std::string(domain::video::kMiniMaxRef2vaLightx2vModelId));
}

void VideoController::generateMiniMaxRef2vaHyperflow(
    const drogon::HttpRequestPtr& req, Callback&& callback) {
  submitMiniMaxRef2va(
      req, std::move(callback),
      std::string(domain::video::kMiniMaxRef2vaHyperflowModelId));
}

void VideoController::generateMiniMaxRef2vaFastH3Omni(
    const drogon::HttpRequestPtr& req, Callback&& callback) {
  submitMiniMaxRef2va(
      req, std::move(callback),
      std::string(domain::video::kMiniMaxRef2vaFastH3OmniModelId));
}

void VideoController::submitMiniMaxRef2va(const drogon::HttpRequestPtr& req,
                                          Callback&& callback,
                                          const std::string& urlModelId) {
  if (!servesGenerations(callback, domain::video::VideoDeployment::Ref2va)) {
    return;
  }
  // The URLs share a deployment class; only the loaded runner's own is served.
  if (urlModelId != domain::video::miniMaxModelId()) {
    callback(videoError(drogon::k404NotFound,
                        "This deployment does not serve that model.",
                        "invalid_request_error"));
    return;
  }
  auto json = req->getJsonObject();
  if (!json) {
    callback(refusal(422, "Invalid JSON body"));
    return;
  }
  Json::Value translated;
  try {
    translated = domain::video::miniMaxRef2vaBody(*json);
  } catch (const domain::video::ValidationErrors& e) {
    callback(validationRefusal(e.detail()));
    return;
  } catch (const domain::video::MediaRequestError& e) {
    callback(refusal(e.status(), e.what()));
    return;
  }
  const int64_t retention = service->jobRetentionSeconds();
  handle(req, std::move(callback), domain::video::VideoRoute::Ref2va,
         &translated, [retention](const Json::Value& job) {
           return domain::video::miniMaxGenerationsJob(job, retention);
         });
}

void VideoController::generateMiniMaxFl2va(const drogon::HttpRequestPtr& req,
                                           Callback&& callback) {
  submitMiniMaxFl2va(req, std::move(callback),
                     std::string(domain::video::kMiniMaxFl2vaModelId));
}

void VideoController::generateMiniMaxFl2vaLightx2v(
    const drogon::HttpRequestPtr& req, Callback&& callback) {
  submitMiniMaxFl2va(req, std::move(callback),
                     std::string(domain::video::kMiniMaxFl2vaLightx2vModelId));
}

void VideoController::generateMiniMaxFl2vaHyperflow(
    const drogon::HttpRequestPtr& req, Callback&& callback) {
  submitMiniMaxFl2va(req, std::move(callback),
                     std::string(domain::video::kMiniMaxFl2vaHyperflowModelId));
}

void VideoController::submitMiniMaxFl2va(const drogon::HttpRequestPtr& req,
                                         Callback&& callback,
                                         const std::string& urlModelId) {
  if (!servesGenerations(callback, domain::video::VideoDeployment::Fl2va)) {
    return;
  }
  // The URLs share a deployment class; only the loaded runner's own is served.
  if (urlModelId != domain::video::miniMaxModelId()) {
    callback(videoError(drogon::k404NotFound,
                        "This deployment does not serve that model.",
                        "invalid_request_error"));
    return;
  }
  auto json = req->getJsonObject();
  if (!json) {
    callback(refusal(422, "Invalid JSON body"));
    return;
  }
  Json::Value translated;
  try {
    translated = domain::video::miniMaxFl2vaBody(*json);
  } catch (const domain::video::ValidationErrors& e) {
    callback(validationRefusal(e.detail()));
    return;
  } catch (const domain::video::MediaRequestError& e) {
    callback(refusal(e.status(), e.what()));
    return;
  }
  // FL2VA takes its keyframes as image_prompts, like `/generations/i2v`; with
  // none it runs text only, which the I2V route would refuse.
  const auto route = translated.isMember("image_prompts")
                         ? domain::video::VideoRoute::I2V
                         : domain::video::VideoRoute::Text;
  const int64_t retention = service->jobRetentionSeconds();
  handle(req, std::move(callback), route, &translated,
         [retention](const Json::Value& job) {
           return domain::video::miniMaxGenerationsJob(job, retention);
         });
}

void VideoController::generateMiniMaxT2vaFastH3(
    const drogon::HttpRequestPtr& req, Callback&& callback) {
  if (!servesGenerations(callback, domain::video::VideoDeployment::H3Text)) {
    return;
  }
  if (domain::video::miniMaxModelId() !=
      domain::video::kMiniMaxT2vaFastH3ModelId) {
    callback(videoError(drogon::k404NotFound,
                        "This deployment does not serve that model.",
                        "invalid_request_error"));
    return;
  }
  auto json = req->getJsonObject();
  if (!json) {
    callback(refusal(422, "Invalid JSON body"));
    return;
  }
  Json::Value translated;
  try {
    translated = domain::video::miniMaxT2vaBody(*json);
  } catch (const domain::video::ValidationErrors& e) {
    callback(validationRefusal(e.detail()));
    return;
  }
  const int64_t retention = service->jobRetentionSeconds();
  handle(req, std::move(callback), domain::video::VideoRoute::Text, &translated,
         [retention](const Json::Value& job) {
           return domain::video::miniMaxGenerationsJob(job, retention);
         });
}

void VideoController::generateWanI2V(const drogon::HttpRequestPtr& req,
                                     Callback&& callback) {
  if (!servesGenerations(callback, domain::video::VideoDeployment::ImageOnly)) {
    return;
  }
  auto json = req->getJsonObject();
  if (!json) {
    callback(refusal(422, "Invalid JSON body"));
    return;
  }
  Json::Value translated;
  try {
    translated = domain::video::wanI2VBody(*json, servedWanI2VSizes());
  } catch (const domain::video::ValidationErrors& e) {
    callback(validationRefusal(e.detail()));
    return;
  } catch (const domain::video::MediaRequestError& e) {
    callback(refusal(e.status(), e.what()));
    return;
  }
  const int64_t retention = service->jobRetentionSeconds();
  handle(req, std::move(callback), domain::video::VideoRoute::I2V, &translated,
         [retention](const Json::Value& job) {
           return domain::video::wanGenerationsJob(job, retention);
         });
}

void VideoController::generateLtx(const drogon::HttpRequestPtr& req,
                                  Callback&& callback) {
  if (!servesGenerations(callback, domain::video::VideoDeployment::Text)) {
    return;
  }
  auto json = req->getJsonObject();
  if (!json) {
    callback(refusal(422, "Invalid JSON body"));
    return;
  }
  Json::Value translated;
  try {
    translated = domain::video::ltxBody(*json);
  } catch (const domain::video::ValidationErrors& e) {
    callback(validationRefusal(e.detail()));
    return;
  }
  const int64_t retention = service->jobRetentionSeconds();
  handle(req, std::move(callback), domain::video::VideoRoute::Text, &translated,
         [retention](const Json::Value& job) {
           return domain::video::ltxGenerationsJob(job, retention);
         });
}

void VideoController::listGenerationsJobs(const drogon::HttpRequestPtr& /*req*/,
                                          Callback&& callback) {
  if (!servesGenerations(callback)) return;
  Json::Value shaped(Json::arrayValue);
  for (const auto& job : service->listJobs()) {
    shaped.append(shapeGenerationsJob(job));
  }
  callback(jsonBody(shaped, drogon::k200OK));
}

void VideoController::getGenerationsJob(const drogon::HttpRequestPtr& /*req*/,
                                        Callback&& callback,
                                        std::string jobId) {
  if (!servesGenerations(callback)) return;
  auto id = service->resolveJobId(jobId);
  auto job = id ? service->getJob(*id) : std::nullopt;
  if (!job) {
    callback(videoError(drogon::k404NotFound, "Job not found",
                        "invalid_request_error"));
    return;
  }
  callback(jsonBody(shapeGenerationsJob(*job), drogon::k200OK));
}

void VideoController::generationsContent(const drogon::HttpRequestPtr& req,
                                         Callback&& callback, std::string jobId,
                                         std::string index) {
  if (!servesGenerations(callback)) return;
  // One output per job. A job that is not completed answers 409 and an unknown
  // one 404, from the download path.
  if (index != "0") {
    callback(videoError(drogon::k404NotFound, "Job has 1 outputs",
                        "invalid_request_error"));
    return;
  }
  download(req, std::move(callback), std::move(jobId));
}

void VideoController::cancelGenerationsJob(
    const drogon::HttpRequestPtr& /*req*/, Callback&& callback,
    std::string jobId) {
  if (!servesGenerations(callback)) return;
  auto id = service->resolveJobId(jobId);
  auto job = id ? service->cancelJob(*id) : std::nullopt;
  if (!job) {
    // As in Python, a final job is a 409 and only an unknown one a 404.
    const auto existing = id ? service->getJob(*id) : std::nullopt;
    if (existing) {
      callback(videoError(drogon::k409Conflict,
                          "Job is already " + (*existing)["status"].asString(),
                          "invalid_request_error"));
      return;
    }
    callback(videoError(drogon::k404NotFound, "Job not found",
                        "invalid_request_error"));
    return;
  }
  callback(jsonBody(shapeGenerationsJob(*job), drogon::k200OK));
}

void VideoController::deleteGenerationsJob(const drogon::HttpRequestPtr& req,
                                           Callback&& callback,
                                           std::string jobId) {
  if (!servesGenerations(callback)) return;
  deleteJob(req, std::move(callback), std::move(jobId));
}

}  // namespace tt::api
