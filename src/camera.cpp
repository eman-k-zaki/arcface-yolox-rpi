#include "camera.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/prctl.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

#include <opencv2/imgcodecs.hpp>

namespace af {

// ----------------------------------------------------------------------------------------------------------
static bool is_arm() {
#if defined(__arm__) || defined(__aarch64__)
    return true;
#else
    return false;
#endif
}

static std::string find_in_path(const std::string& exe) {
    const char* p = std::getenv("PATH");
    std::stringstream ss(p ? p : "/usr/bin:/bin:/usr/local/bin");
    std::string dir;
    while (std::getline(ss, dir, ':')) {
        if (dir.empty()) continue;
        std::string full = dir + "/" + exe;
        if (access(full.c_str(), X_OK) == 0) return full;
    }
    return {};
}

static std::string tail_of_file(const std::string& path, size_t max_lines = 6) {
    std::ifstream f(path);
    std::vector<std::string> lines;
    std::string l;
    while (std::getline(f, l)) if (!l.empty()) lines.push_back(l);
    std::string out;
    for (size_t i = lines.size() > max_lines ? lines.size() - max_lines : 0; i < lines.size(); ++i) out += "    " + lines[i] + "\n";
    return out;
}

// ----------------------------------------------------------------------------------------------------------
Camera::Camera(const std::string& backend, int w, int h, int device_index, const std::string& video_file, int fps) {
    if (!video_file.empty()) {
        cap_.open(video_file);
        if (!cap_.isOpened()) throw std::runtime_error("Could not open video file: " + video_file);
        backend_ = "video-file";
        std::cout << "[camera] Using backend: " << backend_ << std::endl;
        return;
    }
    if (backend != "auto" && backend != "rpicam" && backend != "libcamera" && backend != "opencv")
        throw std::runtime_error("Unknown --backend '" + backend + "' (use auto | rpicam | libcamera | opencv)");

    const bool pi_cam_first = (backend == "auto" && is_arm()) || backend == "rpicam" || backend == "libcamera";
    std::string why_rpicam;
    if (pi_cam_first && backend != "libcamera") {
        if (open_rpicam(w, h, fps, why_rpicam)) backend_ = "rpicam";
        else std::cout << "[camera] rpicam not usable: " << why_rpicam << std::endl;
    }
    if (backend_.empty() && pi_cam_first && backend != "rpicam") {
        if (open_gstreamer(w, h, fps)) backend_ = "libcamera(gstreamer)";
        else if (backend == "libcamera")
            throw std::runtime_error("Could not start libcamera via GStreamer (needs OpenCV built with GStreamer + libcamerasrc). "
                                     "Try --backend rpicam.");
    }
    if (backend_.empty() && backend == "rpicam")
        throw std::runtime_error("Could not start the Pi camera with rpicam-vid: " + why_rpicam);

    if (backend_.empty()) {
        // USB webcam / V4L2. In auto mode on a Pi, scan the /dev/video* nodes because index 0 is often an internal
        // (non-camera) node of the Pi's ISP / video codec.
        const bool scan = (backend == "auto" && is_arm());
        if (!open_v4l2(device_index, w, h, scan))
            throw std::runtime_error("Could not open any camera. For the Pi camera check: rpicam-hello --list-cameras ; "
                                     "for a USB webcam check: ls /dev/video* and try --camera N");
        backend_ = "opencv";
    }
    std::cout << "[camera] Using backend: " << backend_ << std::endl;
}

// ---------------------------------------------- Pi CSI camera via rpicam-vid pipe --------------------------
bool Camera::open_rpicam(int w, int h, int fps, std::string& why) {
    std::string bin = find_in_path("rpicam-vid");
    if (bin.empty()) bin = find_in_path("libcamera-vid");
    if (bin.empty()) { why = "rpicam-vid / libcamera-vid not installed (sudo apt install rpicam-apps)"; return false; }

    child_log_ = "/tmp/arcface_rpicam.log";
    int pfd[2];
    if (pipe(pfd) != 0) { why = "pipe() failed"; return false; }

    std::vector<std::string> args = {bin, "-t", "0", "-n", "--width", std::to_string(w), "--height", std::to_string(h),
                                     "--framerate", std::to_string(fps), "--codec", "mjpeg", "-q", "90", "--flush", "-o", "-"};
    pid_t pid = fork();
    if (pid < 0) { close(pfd[0]); close(pfd[1]); why = "fork() failed"; return false; }
    if (pid == 0) {
        prctl(PR_SET_PDEATHSIG, SIGTERM);              // never leave a zombie rpicam-vid holding the camera
        dup2(pfd[1], STDOUT_FILENO);
        int lg = open(child_log_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (lg >= 0) { dup2(lg, STDERR_FILENO); close(lg); }
        int dn = open("/dev/null", O_RDONLY);
        if (dn >= 0) { dup2(dn, STDIN_FILENO); close(dn); }
        close(pfd[0]); close(pfd[1]);
        std::vector<char*> av;
        for (auto& a : args) av.push_back(const_cast<char*>(a.c_str()));
        av.push_back(nullptr);
        execv(av[0], av.data());
        _exit(127);
    }
    close(pfd[1]);
    child_ = pid;
    fd_ = pfd[0];
    buf_.clear();

    // The first frame must arrive within 10 s (sensor start-up + auto exposure), else we give up and fall back.
    cv::Mat probe;
    if (read_rpicam(probe, 10000)) return true;
    why = "no picture from " + bin + " (is the camera connected / enabled / not used by another program?)\n" + tail_of_file(child_log_);
    stop_child();
    return false;
}

// Reads until a complete JPEG is available. If several are already waiting, decodes only the newest one.
bool Camera::read_rpicam(cv::Mat& frame, int total_timeout_ms) {
    if (fd_ < 0) return false;
    const auto t_start = std::chrono::steady_clock::now();
    auto find_last_jpeg = [&](size_t& s, size_t& e) -> bool {
        // Find the last complete [FFD8 ... FFD9] in buf_.
        size_t end = std::string::npos;
        for (size_t i = buf_.size(); i >= 2; --i)
            if (buf_[i - 2] == 0xFF && buf_[i - 1] == 0xD9) { end = i; break; }
        if (end == std::string::npos) return false;
        size_t start = std::string::npos;
        for (size_t i = end - 2; i-- > 0;)
            if (buf_[i] == 0xFF && buf_[i + 1] == 0xD8) { start = i; break; }
        if (start == std::string::npos) return false;
        s = start; e = end;
        return true;
    };
    for (int guard = 0; guard < 100000; ++guard) {
        pollfd p{fd_, POLLIN, 0};
        if (total_timeout_ms >= 0 &&
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_start).count() > total_timeout_ms)
            return false;
        int r = poll(&p, 1, 500);
        if (r == 0) { if (child_ > 0 && waitpid(child_, nullptr, WNOHANG) == child_) { child_ = -1; close(fd_); fd_ = -1; return false; } continue; }
        if (r < 0) { if (errno == EINTR) continue; return false; }
        uint8_t tmp[1 << 16];
        ssize_t n = ::read(fd_, tmp, sizeof tmp);
        if (n <= 0) { if (child_ > 0) waitpid(child_, nullptr, WNOHANG); child_ = -1; close(fd_); fd_ = -1; return false; }
        buf_.insert(buf_.end(), tmp, tmp + n);
        // drain whatever else is immediately available so we always show the newest picture
        for (;;) {
            pollfd q{fd_, POLLIN, 0};
            if (poll(&q, 1, 0) <= 0) break;
            n = ::read(fd_, tmp, sizeof tmp);
            if (n <= 0) break;
            buf_.insert(buf_.end(), tmp, tmp + n);
        }
        size_t s, e;
        if (find_last_jpeg(s, e)) {
            cv::Mat raw(1, (int)(e - s), CV_8UC1, buf_.data() + s);
            cv::Mat img = cv::imdecode(raw, cv::IMREAD_COLOR);
            buf_.erase(buf_.begin(), buf_.begin() + e);
            if (!img.empty()) { frame = std::move(img); return true; }
        }
        if (buf_.size() > (64u << 20)) buf_.clear();   // runaway safety
    }
    return false;
}

void Camera::stop_child() {
    if (fd_ >= 0) { close(fd_); fd_ = -1; }
    if (child_ > 0) {
        kill(child_, SIGTERM);
        for (int i = 0; i < 40; ++i) {
            if (waitpid(child_, nullptr, WNOHANG) == child_) { child_ = -1; break; }
            usleep(50 * 1000);
        }
        if (child_ > 0) { kill(child_, SIGKILL); waitpid(child_, nullptr, 0); child_ = -1; }
    }
}

// ---------------------------------------------- GStreamer / V4L2 -----------------------------------------
bool Camera::open_gstreamer(int w, int h, int fps) {
    std::string pipe = "libcamerasrc ! video/x-raw,width=" + std::to_string(w) + ",height=" + std::to_string(h) +
                       ",framerate=" + std::to_string(fps) + "/1 ! videoconvert ! video/x-raw,format=BGR ! appsink drop=true max-buffers=1";
    try {
        if (cap_.open(pipe, cv::CAP_GSTREAMER) && cap_.isOpened()) {
            cv::Mat t;
            if (cap_.read(t) && !t.empty()) return true;
        }
    } catch (const cv::Exception&) {}
    cap_.release();
    return false;
}

bool Camera::open_v4l2(int index, int w, int h, bool scan) {
    std::vector<int> tries{index};
    if (scan) for (int i = 0; i < 16; ++i) if (i != index) tries.push_back(i);
    for (int i : tries) {
        try {
            cap_.open(i, cv::CAP_V4L2);
            if (!cap_.isOpened()) cap_.open(i);
            if (!cap_.isOpened()) continue;
            // MJPG gives full frame-rate on USB webcams; one buffer = no stale frames.
            cap_.set(cv::CAP_PROP_FOURCC, cv::VideoWriter::fourcc('M', 'J', 'P', 'G'));
            cap_.set(cv::CAP_PROP_FRAME_WIDTH, w);
            cap_.set(cv::CAP_PROP_FRAME_HEIGHT, h);
            cap_.set(cv::CAP_PROP_BUFFERSIZE, 1);
            cv::Mat t;
            if (cap_.read(t) && !t.empty()) {
                std::cout << "[camera] V4L2 device index " << i << " works (" << t.cols << "x" << t.rows << ")" << std::endl;
                return true;
            }
        } catch (const cv::Exception&) {}
        cap_.release();
    }
    return false;
}

// ----------------------------------------------------------------------------------------------------------
bool Camera::read(cv::Mat& frame) {
    if (fd_ >= 0 || backend_ == "rpicam") return read_rpicam(frame);
    return cap_.read(frame) && !frame.empty();
}

void Camera::interrupt() {
    // Only signals the child; the fd is closed later by release() once the reader thread has finished.
    if (child_ > 0) kill(child_, SIGTERM);
}

void Camera::release() {
    stop_child();
    if (cap_.isOpened()) cap_.release();
}

// ================================================ FrameGrabber ===============================================
FrameGrabber::FrameGrabber(Camera& cam) : cam_(cam) { th_ = std::thread(&FrameGrabber::loop, this); }

void FrameGrabber::loop() {
    while (!stop_) {
        cv::Mat f;
        if (!cam_.read(f)) break;
        {
            std::lock_guard<std::mutex> lk(m_);
            latest_ = std::move(f);
            ++seq_;
        }
        cv_.notify_all();
    }
    ended_ = true;
    cv_.notify_all();
}

bool FrameGrabber::next(cv::Mat& out, uint64_t& seq, int timeout_ms) {
    std::unique_lock<std::mutex> lk(m_);
    cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] { return seq_ > seq || ended_; });
    if (seq_ > seq) { out = latest_; seq = seq_; return true; }
    return false;
}

void FrameGrabber::stop() {
    stop_ = true;
    cam_.interrupt();          // unblocks a pending read (rpicam-vid gets SIGTERM -> pipe EOF)
    if (th_.joinable()) th_.join();
    cam_.release();            // only now close the device / pipe
}

}  // namespace af
