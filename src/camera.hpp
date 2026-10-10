// camera.hpp - one camera interface for the Raspberry Pi (CSI camera module OR USB webcam) and video files.
//
// Backends (--backend):
//   auto     : Raspberry Pi -> rpicam, then libcamera(GStreamer), then USB/V4L2 ; other PCs -> V4L2
//   rpicam   : Pi CSI camera through the rpicam-vid / libcamera-vid tool (MJPEG over a pipe). Most robust:
//              needs no OpenCV-GStreamer support.
//   libcamera: Pi CSI camera through GStreamer libcamerasrc (needs OpenCV built with GStreamer)
//   opencv   : USB webcam / V4L2 device (--camera N)
#pragma once
#include <sys/types.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <opencv2/videoio.hpp>

namespace af {

class Camera {
public:
    Camera(const std::string& backend = "auto", int width = 640, int height = 480, int device_index = 0,
           const std::string& video_file = "", int fps = 30);
    ~Camera() { release(); }
    Camera(const Camera&) = delete;
    Camera& operator=(const Camera&) = delete;

    bool read(cv::Mat& frame);   // blocking; false = camera gone / end of file
    void release();
    void interrupt();            // wake up a blocked read() from another thread (used on shutdown)
    const std::string& backend() const { return backend_; }
    bool is_file() const { return backend_ == "video-file"; }

private:
    bool open_rpicam(int w, int h, int fps, std::string& why);
    bool open_gstreamer(int w, int h, int fps);
    bool open_v4l2(int index, int w, int h, bool scan);
    bool read_rpicam(cv::Mat& frame, int total_timeout_ms = -1);
    void stop_child();

    cv::VideoCapture cap_;
    std::string backend_;
    // rpicam pipe state
    pid_t child_ = -1;
    int fd_ = -1;
    std::vector<uint8_t> buf_;
    std::string child_log_;
};

// Reads the camera on its own thread and always keeps ONLY the newest frame, so a slow detector never makes
// the picture lag behind reality (no queue of stale frames). Frames handed out are never modified afterwards:
// consumers must clone() before drawing on them.
class FrameGrabber {
public:
    explicit FrameGrabber(Camera& cam);
    ~FrameGrabber() { stop(); }
    // Wait (up to timeout_ms) for a frame newer than `seq`. Returns false on timeout or when the camera ended.
    bool next(cv::Mat& out, uint64_t& seq, int timeout_ms = 2000);
    bool alive() const { return !ended_; }
    void stop();

private:
    void loop();
    Camera& cam_;
    std::thread th_;
    std::mutex m_;
    std::condition_variable cv_;
    cv::Mat latest_;
    uint64_t seq_ = 0;
    std::atomic<bool> stop_{false}, ended_{false};
};

}  // namespace af
