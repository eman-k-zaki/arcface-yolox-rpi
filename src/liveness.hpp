// liveness.hpp - MiniFASNet anti-spoof ensemble (port of liveness.py)
#pragma once
#include <array>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ort_util.hpp"
#include "tracker.hpp"

namespace af {

struct LivenessResult {
    std::string state;                    // "ANALYZING" | "REAL" | "SPOOF"
    double score = 0;                     // rolling-average "real" probability
    double paper = 0, real = 0, screen = 0;  // this frame's probabilities
};

class MiniFASNetEnsemble {
public:
    MiniFASNetEnsemble(const std::string& models_dir, bool use_cuda = false);
    // Returns {paper, real, screen} averaged over models
    std::array<double, 3> predict(const cv::Mat& frame_bgr, const Box& box);

private:
    struct Model { double scale; std::unique_ptr<OrtModel> net; };
    std::vector<Model> models_;
    cv::Size input_size_{80, 80};
    bool crop(const cv::Mat& frame, const Box& box, double scale, cv::Mat& out) const;
};

class LivenessDetector {
public:
    static constexpr int HISTORY_LEN = 15;
    static constexpr int MIN_FRAMES_TO_DECIDE = 6;
    static constexpr double REAL_PROB_THRESHOLD = 0.60;

    explicit LivenessDetector(const std::string& antispoof_dir, bool use_cuda = false)
        : model_(antispoof_dir, use_cuda) {}
    // frame_bgr = FULL frame (the model needs context around the face)
    LivenessResult update(Track& track, const cv::Mat& frame_bgr, const Box& box);

private:
    MiniFASNetEnsemble model_;
};

}  // namespace af
