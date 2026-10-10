#pragma once
#include <memory>
#include <string>
#include <vector>
#include <opencv2/core.hpp>
#include "ort_util.hpp"

namespace af {
struct ObjectDetection { cv::Rect box; int class_id = -1; float score = 0.f; std::string label; };

// YOLOX-Nano COCO-80 ONNX detector. Expects the standard exported output [1,N,85]
// (decoded cx,cy,w,h, objectness, 80 class scores) at 416x416.
class ObjectDetector {
public:
    explicit ObjectDetector(const std::string& model_path, bool use_cuda = false,
                            float confidence = 0.35f, float nms_iou = 0.45f);
    std::vector<ObjectDetection> detect(const cv::Mat& frame);
private:
    std::unique_ptr<Ort::Session> session_;
    Ort::AllocatorWithDefaultOptions allocator_;
    std::string input_name_, output_name_;
    int input_w_ = 416, input_h_ = 416;
    float confidence_, nms_iou_;
};
void draw_objects(cv::Mat& frame, const std::vector<ObjectDetection>& detections);
const std::vector<std::string>& coco80_names();
}
