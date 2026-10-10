
#include "object_detector.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/dnn.hpp>

namespace af {

const std::vector<std::string>& coco80_names() {
    static const std::vector<std::string> names = {
        "person", "bicycle", "car", "motorcycle", "airplane", "bus",
        "train", "truck", "boat", "traffic light", "fire hydrant",
        "stop sign", "parking meter", "bench", "bird", "cat", "dog",
        "horse", "sheep", "cow", "elephant", "bear", "zebra",
        "giraffe", "backpack", "umbrella", "handbag", "tie",
        "suitcase", "frisbee", "skis", "snowboard", "sports ball",
        "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup",
        "fork", "knife", "spoon", "bowl", "banana", "apple",
        "sandwich", "orange", "broccoli", "carrot", "hot dog",
        "pizza", "donut", "cake", "chair", "couch", "potted plant",
        "bed", "dining table", "toilet", "tv", "laptop", "mouse",
        "remote", "keyboard", "cell phone", "microwave", "oven",
        "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush"
    };

    return names;
}

ObjectDetector::ObjectDetector(
    const std::string& path,
    bool use_cuda,
    float confidence,
    float nms_iou
)
    : confidence_(confidence),
      nms_iou_(nms_iou) {

    Ort::SessionOptions options_ = make_session_options(use_cuda);

#ifdef _WIN32
    const std::wstring wide_path(path.begin(), path.end());
    session_ = std::make_unique<Ort::Session>(ort_env(), wide_path.c_str(), options_);
#else
    session_ = std::make_unique<Ort::Session>(ort_env(), path.c_str(), options_);
#endif

    if (session_->GetInputCount() != 1 ||
        session_->GetOutputCount() < 1) {
        throw std::runtime_error(
            "YOLOX ONNX must have one input and at least one output"
        );
    }

    auto input_name = session_->GetInputNameAllocated(0, allocator_);
    input_name_ = input_name.get();

    auto output_name = session_->GetOutputNameAllocated(0, allocator_);
    output_name_ = output_name.get();

    const auto input_shape =
        session_->GetInputTypeInfo(0)
            .GetTensorTypeAndShapeInfo()
            .GetShape();

    if (input_shape.size() != 4 ||
        input_shape[2] <= 0 ||
        input_shape[3] <= 0) {
        throw std::runtime_error(
            "Unexpected YOLOX input shape; expected [1,3,H,W]"
        );
    }

    input_h_ = static_cast<int>(input_shape[2]);
    input_w_ = static_cast<int>(input_shape[3]);

    if (input_shape[1] != 3) {
        throw std::runtime_error(
            "YOLOX input must have 3 channels"
        );
    }
}

std::vector<ObjectDetection> ObjectDetector::detect(
    const cv::Mat& frame
) {
    if (frame.empty()) {
        return {};
    }

    // YOLOX letterbox preprocessing.
    // Keep the image at the top-left and pad the remaining area.
    const float ratio = std::min(
        static_cast<float>(input_w_) / frame.cols,
        static_cast<float>(input_h_) / frame.rows
    );

    const int resized_w = static_cast<int>(
        std::round(frame.cols * ratio)
    );

    const int resized_h = static_cast<int>(
        std::round(frame.rows * ratio)
    );

    cv::Mat resized;
    cv::resize(
        frame,
        resized,
        cv::Size(resized_w, resized_h)
    );

    cv::Mat canvas(
        input_h_,
        input_w_,
        CV_8UC3,
        cv::Scalar(114, 114, 114)
    );

    resized.copyTo(
        canvas(cv::Rect(0, 0, resized_w, resized_h))
    );

    // YOLOX expects RGB input with pixel values in the 0..255 range.
    cv::Mat blob = cv::dnn::blobFromImage(
        canvas,
        1.0,
        cv::Size(input_w_, input_h_),
        cv::Scalar(),
        true,   // BGR -> RGB
        false,  // No crop
        CV_32F
    );

    auto memory_info = Ort::MemoryInfo::CreateCpu(
        OrtArenaAllocator,
        OrtMemTypeDefault
    );

    std::array<int64_t, 4> input_shape = {
        1, 3, input_h_, input_w_
    };

    Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
        memory_info,
        blob.ptr<float>(),
        blob.total(),
        input_shape.data(),
        input_shape.size()
    );

    const char* input_names[] = {
        input_name_.c_str()
    };

    const char* output_names[] = {
        output_name_.c_str()
    };

    auto results = session_->Run(
        Ort::RunOptions{nullptr},
        input_names,
        &input_tensor,
        1,
        output_names,
        1
    );

    if (results.empty() || !results[0].IsTensor()) {
        throw std::runtime_error(
            "YOLOX returned an invalid output tensor"
        );
    }

    const auto output_info =
        results[0].GetTensorTypeAndShapeInfo();

    const auto output_shape = output_info.GetShape();

    if (output_shape.size() != 3 ||
        output_shape[0] != 1 ||
        output_shape[1] <= 0 ||
        output_shape[2] < 85) {
        throw std::runtime_error(
            "Unexpected YOLOX output; expected [1,N,85]"
        );
    }

    const float* data = results[0].GetTensorData<float>();

    const int rows = static_cast<int>(output_shape[1]);
    const int cols = static_cast<int>(output_shape[2]);

    // This decoding matches the common raw YOLOX output layout:
    // 416x416 input -> strides 8, 16, 32 -> 3549 predictions.
    // Each row contains x, y, w, h, objectness, and class scores.
    const std::array<int, 3> strides = {8, 16, 32};

    std::array<int, 3> grid_widths = {
        input_w_ / 8,
        input_w_ / 16,
        input_w_ / 32
    };

    std::array<int, 3> grid_heights = {
        input_h_ / 8,
        input_h_ / 16,
        input_h_ / 32
    };

    const int expected_rows =
        grid_widths[0] * grid_heights[0] +
        grid_widths[1] * grid_heights[1] +
        grid_widths[2] * grid_heights[2];

    if (rows != expected_rows ||
        input_w_ % 32 != 0 ||
        input_h_ % 32 != 0) {
        throw std::runtime_error(
            "YOLOX output layout does not match raw YOLOX decoding"
        );
    }

    std::vector<cv::Rect> boxes;
    std::vector<float> scores;
    std::vector<int> class_ids;

    boxes.reserve(100);
    scores.reserve(100);
    class_ids.reserve(100);

    for (int i = 0; i < rows; ++i) {
        const float* p =
            data + static_cast<size_t>(i) * cols;

        const float objectness = p[4];

        if (!std::isfinite(objectness) ||
            objectness < confidence_) {
            continue;
        }

        // Find the class with the highest probability.
        int class_id = 0;
        float class_score = p[5];

        for (int c = 1; c < 80; ++c) {
            if (p[5 + c] > class_score) {
                class_score = p[5 + c];
                class_id = c;
            }
        }

        const float score = objectness * class_score;

        if (!std::isfinite(score) ||
            score < confidence_) {
            continue;
        }

        // Identify which YOLOX feature map contains this prediction.
        int grid_width = 0;
        int stride = 0;
        int grid_index = 0;

        const int first_map_size =
            grid_widths[0] * grid_heights[0];

        const int second_map_size =
            grid_widths[1] * grid_heights[1];

        if (i < first_map_size) {
            grid_width = grid_widths[0];
            stride = strides[0];
            grid_index = i;
        } else if (i < first_map_size + second_map_size) {
            grid_width = grid_widths[1];
            stride = strides[1];
            grid_index = i - first_map_size;
        } else {
            grid_width = grid_widths[2];
            stride = strides[2];
            grid_index = i - first_map_size - second_map_size;
        }

        const float grid_x = static_cast<float>(
            grid_index % grid_width
        );

        const float grid_y = static_cast<float>(
            grid_index / grid_width
        );

        // Decode raw YOLOX coordinates into input-image pixels.
        const float cx = (p[0] + grid_x) * stride;
        const float cy = (p[1] + grid_y) * stride;
        const float w = std::exp(p[2]) * stride;
        const float h = std::exp(p[3]) * stride;

        if (!std::isfinite(cx) ||
            !std::isfinite(cy) ||
            !std::isfinite(w) ||
            !std::isfinite(h) ||
            w <= 0.0f ||
            h <= 0.0f) {
            continue;
        }

        // Map the decoded box back to the original camera frame.
        int x1 = static_cast<int>(
            std::round((cx - w / 2.0f) / ratio)
        );

        int y1 = static_cast<int>(
            std::round((cy - h / 2.0f) / ratio)
        );

        int x2 = static_cast<int>(
            std::round((cx + w / 2.0f) / ratio)
        );

        int y2 = static_cast<int>(
            std::round((cy + h / 2.0f) / ratio)
        );

        x1 = std::clamp(x1, 0, frame.cols - 1);
        y1 = std::clamp(y1, 0, frame.rows - 1);
        x2 = std::clamp(x2, 0, frame.cols - 1);
        y2 = std::clamp(y2, 0, frame.rows - 1);

        if (x2 <= x1 || y2 <= y1) {
            continue;
        }

        boxes.emplace_back(
            x1,
            y1,
            x2 - x1,
            y2 - y1
        );

        scores.push_back(score);
        class_ids.push_back(class_id);
    }

    // Remove overlapping detections of the same objects.
    std::vector<int> keep;

    cv::dnn::NMSBoxes(
        boxes,
        scores,
        confidence_,
        nms_iou_,
        keep
    );

    std::vector<ObjectDetection> detections;
    detections.reserve(keep.size());

    const auto& names = coco80_names();

    for (int index : keep) {
        const int class_id = class_ids[index];

        detections.push_back({
            boxes[index],
            class_id,
            scores[index],
            names.at(static_cast<size_t>(class_id))
        });
    }

    return detections;
}

void draw_objects(
    cv::Mat& frame,
    const std::vector<ObjectDetection>& detections
) {
    for (const auto& detection : detections) {
        cv::rectangle(
            frame,
            detection.box,
            cv::Scalar(255, 180, 0),
            2,
            cv::LINE_AA
        );

        char label[128];

        std::snprintf(
            label,
            sizeof(label),
            "%s %.0f%%",
            detection.label.c_str(),
            detection.score * 100.0f
        );

        const int y = std::max(
            18,
            detection.box.y - 5
        );

        cv::putText(
            frame,
            label,
            cv::Point(detection.box.x, y),
            cv::FONT_HERSHEY_SIMPLEX,
            0.48,
            cv::Scalar(255, 180, 0),
            2,
            cv::LINE_AA
        );
    }
}

} // namespace af