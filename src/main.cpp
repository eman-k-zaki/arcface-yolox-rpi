// ArcFace+ Live (C++) - Raspberry Pi edition.
// Secure attendance: face recognition (InsightFace buffalo_l) + anti-spoof liveness (MiniFASNet)
// + YOLOX-Nano object detection + attendance CSV / Excel reports.
//
// Pi performance design:
//   * camera is read on its own thread and only the NEWEST frame is kept (no lag);
//   * detection / recognition / liveness run on a worker thread, the picture on screen never freezes;
//   * the expensive ArcFace embedding is re-computed only when needed (new face, unsure identity, face moved,
//     or every REVERIFY_EVERY processed frames) - --reverify 1 restores "embed every frame";
//   * YOLOX runs every OBJECTS_EVERY processed frames;
//   * all ONNX Runtime sessions share ONE thread pool.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

#include "attendance.hpp"
#include "camera.hpp"
#include "common.hpp"
#include "face_engine.hpp"
#include "gallery.hpp"
#include "hud.hpp"
#include "liveness.hpp"
#include "object_detector.hpp"
#include "report.hpp"
#include "tracker.hpp"

namespace fs = std::filesystem;
using namespace af;

// ------------------------------- configuration (same defaults as the Python script) -------------------------------
static const int ENTRY_CONFIRMATION_FRAMES = 3;
static const double LEAVE_TIMEOUT = 10;
static double RECOGNITION_THRESHOLD = 0.45;
static const double AUDIT_LOG_COOLDOWN_SECONDS = 5.0;
static int PROCESS_EVERY_N_FRAMES = 1;      // live camera: process the newest frame as soon as the worker is free

// Anti-flicker: the verdict of a tracked face only changes when the rolling "real" score is clearly on the
// other side AND stays there for several frames.
static const double LIVE_ENTER = 0.65, SPOOF_ENTER = 0.45;
static const int SWITCH_FRAMES = 5;
// Nothing is written unless it is CERTAIN:
static double WARMUP_SECONDS = 3.0;
static const size_t IDENTITY_FRAMES = 3;

// Pi speed knobs (see header comment)
static int REVERIFY_EVERY = 3;     // confirmed known face: re-run ArcFace every N processed frames
static int UNKNOWN_EVERY = 2;      // unknown face: re-run ArcFace every N processed frames
static int OBJECTS_EVERY = 3;      // run YOLOX every N processed frames

static std::atomic<bool> g_stop{false};
static void on_signal(int) { g_stop = true; }

struct Options {
    std::string base_dir = ".", models, gallery, antispoof, objects_model, backend = "auto", video, snapshot;
    int camera_index = 0, width = 640, height = 480, det_size = 320, fps = 30;
    bool window = false, cuda = false, no_objects = false, selftest = false, camera_test = false;
};

// ------------------------------- liveness verdict (anti-flicker) -------------------------------
static std::string spoof_kind(const Track& t) {
    double paper = 0, screen = 0;
    for (auto& [p, s] : t.ps) { paper += p; screen += s; }
    paper /= t.ps.size(); screen /= t.ps.size();
    return paper > screen ? "PRINTED PHOTO" : "PHONE/SCREEN";
}

// Stable status for a face: nullopt while analysing, else "LIVE" / "NOT LIVE - PRINTED PHOTO" / "NOT LIVE - PHONE/SCREEN"
static std::optional<std::string> live_status(Track& track, const LivenessResult& live) {
    if (live.state == "ANALYZING") return std::nullopt;
    double s = live.score;
    if (track.verdict.empty()) {   // first decision after warm-up
        track.verdict = live.state == "REAL" ? "LIVE" : "SPOOF";
        track.streak = 0;
        if (track.verdict == "SPOOF") track.kind = spoof_kind(track);
    } else {
        std::string cand = s >= LIVE_ENTER ? "LIVE" : s <= SPOOF_ENTER ? "SPOOF" : track.verdict;
        if (cand == track.verdict) track.streak = 0;
        else if (++track.streak >= SWITCH_FRAMES) {
            track.verdict = cand; track.streak = 0;
            if (cand == "SPOOF") track.kind = spoof_kind(track);
        }
    }
    return track.verdict == "LIVE" ? std::string("LIVE") : "NOT LIVE - " + track.kind;
}

struct App {
    Gallery gallery;
    std::unique_ptr<FaceEngine> engine;
    SimpleTracker tracker;
    std::unique_ptr<LivenessDetector> liveness;
    std::unique_ptr<ObjectDetector> objects;
    std::unique_ptr<AuditLog> audit;
};

static bool ids_sure(const Track& t, const std::string& name) {
    return t.ids.size() == IDENTITY_FRAMES &&
           std::all_of(t.ids.begin(), t.ids.end(), [&](const std::string& s) { return s == name; });
}

// Detect + recognise + liveness-check every face. scores: {(name, live_status): match_score} ONLY for faces
// that are certain (same person on IDENTITY_FRAMES consecutive FRESH embeddings AND liveness decided AND warmed up).
static void analyze(App& app, const cv::Mat& frame, int frame_count, const TimePoint& now, bool record,
                    std::vector<FaceItem>& items, std::map<PKey, double>& scores) {
    const int H = frame.rows, W = frame.cols;
    auto faces = app.engine->detect_faces(frame);
    std::vector<Box> boxes;
    for (auto& f : faces) {
        int x1 = (int)f.bbox[0], y1 = (int)f.bbox[1], x2 = (int)f.bbox[2], y2 = (int)f.bbox[3];  // astype(int) truncates
        boxes.push_back({std::max(0, x1), std::max(0, y1), std::min(W - 1, x2), std::min(H - 1, y2)});
    }
    auto tracks = app.tracker.update(boxes);

    items.clear();
    scores.clear();
    for (size_t i = 0; i < faces.size(); ++i) {
        Track& track = *tracks[i];
        const Box& box = boxes[i];

        // ---- identity: run the (expensive) ArcFace embedding only when it is really needed
        int period = 1;
        if (track.emb_valid) period = track.emb_known ? (ids_sure(track, track.emb_name) ? REVERIFY_EVERY : 1) : UNKNOWN_EVERY;
        bool moved = track.emb_valid && box_iou(box, track.emb_box) < 0.5;
        ++track.since_embed;
        if (!track.emb_valid || moved || track.since_embed >= period) {
            auto emb = app.engine->embed(frame, faces[i].kps);
            auto [n, sc] = match_identity(app.gallery, emb);
            track.emb_known = !n.empty() && sc >= RECOGNITION_THRESHOLD;
            track.emb_name = track.emb_known ? n : "";
            track.emb_score = sc;
            track.emb_valid = true;
            track.since_embed = 0;
            track.emb_box = box;
            track.ids.push_back(track.emb_name);
            if (track.ids.size() > IDENTITY_FRAMES) track.ids.pop_front();
        }
        const bool known = track.emb_known;
        const std::string name = track.emb_name;
        const double score = track.emb_score;
        std::string shown = known ? name : "Unknown";

        LivenessResult live = app.liveness->update(track, frame, box);
        track.ps.emplace_back(live.paper, live.screen);
        if (track.ps.size() > 15) track.ps.pop_front();

        auto ls = live_status(track, live);
        bool identity_sure = !known || ids_sure(track, name);

        FaceItem it;
        it.state = "CHECKING"; it.tag = "CHECKING";
        if (!ls || !identity_sure || !record) {
            it.label = "checking: " + shown; it.color = AMBER_BGR;
        } else {
            if (*ls == "LIVE") {
                it.label = "live: " + shown; it.color = GREEN_BGR; it.state = "LIVE"; it.tag = "LIVE";
            } else {
                std::string kind = ls->substr(std::string("NOT LIVE - ").size());
                it.label = "unlive [" + kind + "]: " + shown; it.color = RED_BGR; it.state = "SPOOF";
                it.tag = std::string("SPOOF - ") + (kind.find("PHONE") != std::string::npos ? "PHONE" : "PHOTO");
            }
            if (known) {
                double& s = scores[{name, *ls}];
                s = std::max(s, score);
                app.audit->log(name, score, box, frame_count, now, *ls);
            }
        }
        it.box = box; it.name = shown; it.score = score; it.real = live.score; it.known = known;
        items.push_back(std::move(it));
    }
}

// One full processing step for one camera frame (used by the worker thread and by the video-file loop).
struct Results {
    std::vector<FaceItem> items;
    std::vector<ObjectDetection> objects;
};

static void process_one(App& app, AttendanceManager& attendance, std::mutex& att_m, const cv::Mat& frame, int frame_count,
                        bool record, Results& out, int& processed_counter) {
    TimePoint now = now_tp();
    std::map<PKey, double> scores;
    std::vector<FaceItem> items;
    analyze(app, frame, frame_count, now, record, items, scores);
    out.items = std::move(items);

    if (app.objects && (processed_counter % OBJECTS_EVERY) == 0) {
        try {
            out.objects = app.objects->detect(frame);
        } catch (const std::exception& e) {
            std::cerr << "[WARN] Object detector failed (" << e.what() << ") - object detection switched off.\n";
            app.objects.reset();
            out.objects.clear();
        }
    }
    ++processed_counter;
    // Every recognised face is recorded WITH its live status (LIVE / NOT LIVE - kind).
    std::lock_guard<std::mutex> lk(att_m);
    attendance.process_recognized_people(scores, now);
    attendance.check_for_exits(scores, now);
}

// ------------------------------- helpers -------------------------------
using Clock = std::chrono::steady_clock;
static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

static void usage() {
    std::cout <<
R"(arcface_live - secure attendance (face recognition + liveness + object detection), Raspberry Pi edition

  --base-dir DIR    folder holding models/, antispoof_models/, face_gallery.bin; CSV/Excel files are
                    written here too (default: current directory)
  --models DIR      folder with det_10g.onnx + w600k_r50.onnx   (default: <base>/models)
  --objects-model FILE  YOLOX-Nano COCO-80 ONNX (default: <base>/models/yolox_nano.onnx)
  --antispoof DIR   MiniFASNet .onnx folder                      (default: <base>/antispoof_models)
  --gallery FILE    face_gallery.bin                             (default: <base>/face_gallery.bin)

 camera
  --backend B       auto | rpicam | libcamera | opencv   (default auto)
                      auto      Pi: CSI camera via rpicam-vid -> GStreamer -> USB webcam
                      rpicam    Pi camera module through rpicam-vid / libcamera-vid
                      libcamera Pi camera module through GStreamer libcamerasrc
                      opencv    USB webcam (V4L2)
  --camera N        USB camera index (default 0; auto mode scans for a working one)
  --width/--height  capture size (default 640x480)
  --fps N           camera frame rate (default 30)
  --video FILE      read frames from a video file instead of a camera (testing)

 speed / accuracy
  --det-size N      face detector input size (default 320; 256 = faster, 416 = sees smaller faces)
  --threshold X     recognition threshold (default 0.45)
  --warmup SEC      seconds to show-only before recording (default 3)
  --reverify N      re-run ArcFace on a confirmed face every N processed frames (default 3; 1 = every frame)
  --objects-every N run the object detector every N processed frames (default 3)
  --no-objects      disable object detection completely
  --every N         only process every N-th camera frame (default 1)

 display / tools
  --no-window       headless mode (prints detections instead of showing a window)
  --window          force the window on
  --snapshot FILE   headless helper: also draw the HUD and save the latest frame to FILE (jpg/png)
  --selftest        load every model, time each stage, print the expected FPS and exit (no camera needed)
  --camera-test     open the camera, grab 30 frames, save /tmp/camera_test.jpg and exit
  --cuda            try the CUDA execution provider (needs a GPU build of ONNX Runtime; not for the Pi)
Press 'q' in the window (or Ctrl+C) to quit. Environment: AF_THREADS=N limits the compute threads.
)";
}

static int run_camera_test(const Options& o) {
    try {
        Camera cam(o.backend, o.width, o.height, o.camera_index, o.video, o.fps);
        cv::Mat f, last;
        auto t0 = Clock::now();
        int n = 0;
        for (; n < 30; ++n) { if (!cam.read(f)) break; last = f.clone(); }
        double s = ms_since(t0) / 1000.0;
        if (last.empty()) { std::cerr << "ERROR: camera opened but gave no frames.\n"; return 1; }
        cv::imwrite("/tmp/camera_test.jpg", last);
        std::cout << "Camera OK: backend=" << cam.backend() << " size=" << last.cols << "x" << last.rows << " frames=" << n
                  << " ~" << (n / std::max(s, 1e-3)) << " fps. Saved /tmp/camera_test.jpg\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}

static int run_selftest(const Options& o, const fs::path& models, const fs::path& antispoof, const std::string& objects_model,
                        const std::string& gallery_path) {
    try {
        auto t0 = Clock::now();
        Gallery g = load_gallery(gallery_path);
        std::cout << "gallery: " << g.size() << " people\n";
        FaceEngine engine((models / "det_10g.onnx").string(), (models / "w600k_r50.onnx").string(), cv::Size(o.det_size, o.det_size),
                          0.5f, 0.4f, o.cuda);
        MiniFASNetEnsemble live(antispoof.string(), o.cuda);
        std::unique_ptr<ObjectDetector> obj;
        if (!o.no_objects && fs::exists(objects_model)) obj = std::make_unique<ObjectDetector>(objects_model, o.cuda, 0.35f, 0.45f);
        std::cout << "models loaded in " << (int)ms_since(t0) << " ms, threads=" << ort_threads() << "\n";

        cv::Mat img(o.height, o.width, CV_8UC3);
        cv::randu(img, cv::Scalar::all(60), cv::Scalar::all(200));
        const std::array<cv::Point2f, 5> kps = {{{o.width * 0.42f, o.height * 0.40f}, {o.width * 0.58f, o.height * 0.40f},
                                                 {o.width * 0.50f, o.height * 0.50f}, {o.width * 0.44f, o.height * 0.60f},
                                                 {o.width * 0.56f, o.height * 0.60f}}};
        const Box box{(int)(o.width * 0.35), (int)(o.height * 0.25), (int)(o.width * 0.65), (int)(o.height * 0.75)};
        auto bench = [&](const char* name, auto&& fn) {
            fn();                                   // warm-up (first run allocates)
            const int reps = 5;
            auto t = Clock::now();
            for (int i = 0; i < reps; ++i) fn();
            double ms = ms_since(t) / reps;
            std::printf("  %-34s %8.1f ms\n", name, ms);
            return ms;
        };
        std::cout << "per-stage time (" << o.width << "x" << o.height << " frame):\n";
        double det = bench("face detector (SCRFD)", [&] { engine.detect_faces(img); });
        double emb = bench("face recognition (ArcFace R50)", [&] { engine.embed(img, kps); });
        double lv = bench("liveness (2x MiniFASNet)", [&] { live.predict(img, box); });
        double ob = obj ? bench("object detector (YOLOX-Nano)", [&] { obj->detect(img); }) : 0.0;

        double per_cycle = det + lv + (emb / std::max(1, REVERIFY_EVERY)) + ob / std::max(1, OBJECTS_EVERY);
        double naive = det + lv + emb + ob;
        std::printf("estimated, 1 face in view, confirmed: %.1f ms per cycle  ->  ~%.1f processed frames/s\n", per_cycle, 1000.0 / per_cycle);
        std::printf("same hardware, no optimisations      : %.1f ms per cycle  ->  ~%.1f processed frames/s\n", naive, 1000.0 / naive);
        std::cout << "SELFTEST OK\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "SELFTEST FAILED: " << e.what() << "\n";
        return 1;
    }
}

int main(int argc, char** argv) {
    Options o;
#if defined(_WIN32) || defined(__APPLE__)
    o.window = true;
#else
    o.window = std::getenv("DISPLAY") != nullptr || std::getenv("WAYLAND_DISPLAY") != nullptr;
#endif
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) { std::cerr << "missing value for " << a << "\n"; std::exit(2); }
            return argv[++i];
        };
        try {
            if (a == "-h" || a == "--help") { usage(); return 0; }
            else if (a == "--base-dir") o.base_dir = next();
            else if (a == "--models") o.models = next();
            else if (a == "--antispoof") o.antispoof = next();
            else if (a == "--objects-model") o.objects_model = next();
            else if (a == "--gallery") o.gallery = next();
            else if (a == "--camera") o.camera_index = std::stoi(next());
            else if (a == "--backend") o.backend = next();
            else if (a == "--video") o.video = next();
            else if (a == "--width") o.width = std::stoi(next());
            else if (a == "--height") o.height = std::stoi(next());
            else if (a == "--fps") o.fps = std::max(1, std::stoi(next()));
            else if (a == "--det-size") o.det_size = std::stoi(next());
            else if (a == "--threshold") RECOGNITION_THRESHOLD = std::stod(next());
            else if (a == "--warmup") WARMUP_SECONDS = std::stod(next());
            else if (a == "--every") PROCESS_EVERY_N_FRAMES = std::max(1, std::stoi(next()));
            else if (a == "--reverify") REVERIFY_EVERY = std::max(1, std::stoi(next()));
            else if (a == "--objects-every") OBJECTS_EVERY = std::max(1, std::stoi(next()));
            else if (a == "--no-objects") o.no_objects = true;
            else if (a == "--snapshot") o.snapshot = next();
            else if (a == "--no-window") o.window = false;
            else if (a == "--window") o.window = true;
            else if (a == "--cuda") o.cuda = true;
            else if (a == "--selftest") o.selftest = true;
            else if (a == "--camera-test") o.camera_test = true;
            else { std::cerr << "unknown option: " << a << "\n"; usage(); return 2; }
        } catch (const std::exception&) {
            std::cerr << "bad value for " << a << "\n";
            return 2;
        }
    }
    if (o.det_size < 64 || o.det_size % 32 != 0) { std::cerr << "--det-size must be a multiple of 32 (e.g. 256, 320, 416)\n"; return 2; }

    fs::path base = o.base_dir;
    if (o.models.empty()) o.models = (base / "models").string();
    if (o.antispoof.empty()) o.antispoof = (base / "antispoof_models").string();
    if (o.gallery.empty()) o.gallery = (base / "face_gallery.bin").string();
    if (o.objects_model.empty()) o.objects_model = (base / "models" / "yolox_nano.onnx").string();
    ReportPaths rp{(base / "attendance.csv").string(), (base / "attendance_details.csv").string(),
                   (base / "master_recognition_log.csv").string(), (base / "attendance_report.xlsx").string()};

    if (o.camera_test) return run_camera_test(o);
    if (o.selftest) return run_selftest(o, o.models, o.antispoof, o.objects_model, o.gallery);

    std::signal(SIGINT, on_signal);
    std::signal(SIGTERM, on_signal);
    App app;
    try {
        log_line("Loading face gallery...");
        app.gallery = load_gallery(o.gallery);
        std::string names = "[";
        for (auto& [n, _] : app.gallery) names += std::string(names.size() > 1 ? ", " : "") + "'" + n + "'";
        log_line("Known people: " + names + "]");
        for (auto& [n, p] : app.gallery) log_line("  " + n + ": " + std::to_string(p.rows) + " enrolled photo(s)");
        if (app.gallery.empty()) log_line("!! WARNING: gallery is EMPTY - nothing can ever match.");

        log_line("Loading InsightFace (buffalo_l, detection + recognition only)... (first start takes a few seconds on a Pi)");
        app.engine = std::make_unique<FaceEngine>((fs::path(o.models) / "det_10g.onnx").string(),
                                                  (fs::path(o.models) / "w600k_r50.onnx").string(),
                                                  cv::Size(o.det_size, o.det_size), 0.5f, 0.4f, o.cuda);
        log_line("Ready.");
        if (o.no_objects) {
            log_line("Object detection disabled (--no-objects).");
        } else if (!fs::exists(o.objects_model)) {
            std::cerr << "[WARN] Object model missing (" << o.objects_model << ") - continuing WITHOUT object detection. "
                      << "Run scripts/get_models.sh to get it.\n";
        } else {
            log_line("Loading YOLOX-Nano general-object detector (COCO-80)...");
            app.objects = std::make_unique<ObjectDetector>(o.objects_model, o.cuda, 0.35f, 0.45f);
            log_line("Object detector ready.");
        }
        app.audit = std::make_unique<AuditLog>(rp.audit_csv, AUDIT_LOG_COOLDOWN_SECONDS);
        app.audit->init();
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }

    std::unique_ptr<AttendanceManager> attendance;
    std::unique_ptr<Camera> cam;
    try {
        attendance = std::make_unique<AttendanceManager>(rp.attendance_csv, rp.details_csv, ENTRY_CONFIRMATION_FRAMES, LEAVE_TIMEOUT);
        app.liveness = std::make_unique<LivenessDetector>(o.antispoof, o.cuda);
        cam = std::make_unique<Camera>(o.backend, o.width, o.height, o.camera_index, o.video, o.fps);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    log_line("Started. Press 'q' to quit (Ctrl+C if headless).");

    std::mutex att_m, res_m;
    Results shown_results;                       // latest results, shared with the display loop
    std::atomic<double> proc_fps{0.0};
    std::atomic<bool> window_on{o.window};
    const double started_at = wall_clock_seconds();
    const std::string win_title = "Secure Attendance (press 'q' to quit)";
    int processed_counter = 0, report_counter = 0;

    // Draws HUD + objects on `frame` (a private copy) and shows it. Returns false when the user pressed q / ESC.
    auto show = [&](cv::Mat& frame, const Results& r) -> bool {
        {
            std::lock_guard<std::mutex> lk(att_m);
            draw_hud(frame, r.items, proc_fps.load(), *attendance, started_at, WARMUP_SECONDS);
        }
        draw_objects(frame, r.objects);
        try {
            cv::imshow(win_title, frame);
            int k = cv::waitKey(1);
            if (k >= 0 && ((k & 0xFF) == 'q' || (k & 0xFF) == 27)) return false;
        } catch (const cv::Exception&) {
            std::cerr << "[WARN] Cannot open a window (no display / OpenCV built without GUI); running headless.\n";
            window_on = false;
        }
        return true;
    };
    auto headless_report = [&](const cv::Mat& frame, const Results& r, int frame_count) {
        if (!o.snapshot.empty() && (++report_counter % 10) == 0) {
            cv::Mat snap = frame.clone();
            {
                std::lock_guard<std::mutex> lk(att_m);
                draw_hud(snap, r.items, proc_fps.load(), *attendance, started_at, WARMUP_SECONDS);
            }
            draw_objects(snap, r.objects);
            cv::imwrite(o.snapshot, snap);
        }
        (void)frame_count;
        for (auto& it : r.items) {
            char b[64];
            std::snprintf(b, sizeof b, "  match=%.2f real=%.2f", it.score, it.real);
            log_line(it.label + b);
        }
    };

    try {
        if (cam->is_file()) {
            // ------------------------- video file: simple synchronous loop (deterministic, for testing) -----------
            int frame_count = 0;
            cv::Mat frame;
            double prev = wall_clock_seconds();
            while (!g_stop) {
                if (!cam->read(frame)) { log_line("End of video / failed to read frame."); break; }
                ++frame_count;
                if (frame_count % std::max(1, PROCESS_EVERY_N_FRAMES) == 0) {
                    Results r;
                    r.objects = shown_results.objects;
                    process_one(app, *attendance, att_m, frame, frame_count, (wall_clock_seconds() - started_at) >= WARMUP_SECONDS,
                                r, processed_counter);
                    if (!app.objects) r.objects.clear();
                    shown_results = std::move(r);
                    double now = wall_clock_seconds();
                    proc_fps = proc_fps.load() * 0.8 + (1.0 / std::max(now - prev, 1e-6)) * 0.2;
                    prev = now;
                    if (!window_on) headless_report(frame, shown_results, frame_count);
                }
                if (window_on) {
                    cv::Mat disp = frame.clone();
                    if (!show(disp, shown_results)) break;
                }
            }
        } else {
            // ------------------------- live camera: grabber thread + worker thread + display loop ------------------
            FrameGrabber grabber(*cam);

            std::mutex jm;
            std::condition_variable jcv;
            cv::Mat job;
            uint64_t job_seq = 0;
            bool has_job = false, busy = false, worker_stop = false;

            std::thread worker([&] {
                double prev = wall_clock_seconds();
                int objects_counter = 0;
                Results local;
                while (true) {
                    cv::Mat frame;
                    uint64_t seq;
                    {
                        std::unique_lock<std::mutex> lk(jm);
                        jcv.wait(lk, [&] { return has_job || worker_stop; });
                        if (worker_stop) return;
                        frame = std::move(job);
                        seq = job_seq;
                        has_job = false;
                        busy = true;
                    }
                    try {
                        Results r;
                        r.objects = local.objects;   // keep the last boxes between YOLOX runs
                        process_one(app, *attendance, att_m, frame, (int)seq, (wall_clock_seconds() - started_at) >= WARMUP_SECONDS, r,
                                    objects_counter);
                        if (!app.objects) r.objects.clear();
                        local = r;
                        {
                            std::lock_guard<std::mutex> lk(res_m);
                            shown_results = r;
                        }
                        double now = wall_clock_seconds();
                        proc_fps = proc_fps.load() * 0.8 + (1.0 / std::max(now - prev, 1e-6)) * 0.2;
                        prev = now;
                        if (!window_on) headless_report(frame, local, (int)seq);
                    } catch (const std::exception& e) {
                        std::cerr << "ERROR in processing thread: " << e.what() << "\n";
                        g_stop = true;
                    }
                    std::lock_guard<std::mutex> lk(jm);
                    busy = false;
                }
            });

            cv::Mat frame;
            uint64_t seq = 0, last_submitted = 0;
            while (!g_stop) {
                if (!grabber.next(frame, seq, 1500)) {
                    if (!grabber.alive()) { log_line("Camera stopped delivering frames."); break; }
                    continue;
                }
                {
                    std::lock_guard<std::mutex> lk(jm);
                    if (!busy && !has_job && seq - last_submitted >= (uint64_t)PROCESS_EVERY_N_FRAMES) {
                        job = frame;               // frames are immutable once published - sharing is safe
                        job_seq = seq;
                        has_job = true;
                        last_submitted = seq;
                        jcv.notify_one();
                    }
                }
                if (window_on) {
                    Results r;
                    {
                        std::lock_guard<std::mutex> lk(res_m);
                        r = shown_results;
                    }
                    cv::Mat disp = frame.clone();   // never draw on the shared frame
                    if (!show(disp, r)) break;
                }
            }
            g_stop = true;
            {
                std::lock_guard<std::mutex> lk(jm);
                worker_stop = true;
            }
            jcv.notify_all();
            worker.join();
            grabber.stop();
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
    }

    // finally:
    cam->release();
    try { cv::destroyAllWindows(); } catch (...) {}
    attendance->close_all();
    export_report(rp);
    return 0;
}
