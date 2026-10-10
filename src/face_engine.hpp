// face_engine.hpp - InsightFace buffalo_l in C++ : SCRFD detector (det_10g.onnx)
// + ArcFace recognition (w600k_r50.onnx), same pre/post-processing as the
// Python `FaceAnalysis(name="buffalo_l", allowed_modules=["detection","recognition"])`.
#pragma once
#include <array>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "ort_util.hpp"

namespace af {

struct Face {
    std::array<float, 4> bbox{};            // x1,y1,x2,y2 (float, original image coords)
    float det_score = 0;
    std::array<cv::Point2f, 5> kps{};       // 5 landmarks
    std::vector<float> normed_embedding;    // 512-d, L2-normalised
};

class FaceEngine {
public:
    FaceEngine(const std::string& det_model, const std::string& rec_model,
               cv::Size det_size = {320, 320}, float det_thresh = 0.5f, float nms_thresh = 0.4f,
               bool use_cuda = false);

    // Detect + recognise every face (== face_app.get(frame))
    std::vector<Face> get(const cv::Mat& bgr);
    // Detection only (bbox + 5 landmarks, NO embedding). The caller embeds only the faces that need it - the
    // ArcFace R50 pass is by far the most expensive step on a Raspberry Pi.
    std::vector<Face> detect_faces(const cv::Mat& bgr);
    std::vector<float> embed(const cv::Mat& bgr, const std::array<cv::Point2f, 5>& kps);

private:
    void detect(const cv::Mat& bgr, std::vector<Face>& out);
    OrtModel det_, rec_;
    cv::Size det_size_;
    float det_thresh_, nms_thresh_;
};

// Umeyama similarity transform (== skimage SimilarityTransform.estimate) mapping src->dst
cv::Mat estimate_similarity(const std::array<cv::Point2f, 5>& src, const std::array<cv::Point2f, 5>& dst);

}  // namespace af
