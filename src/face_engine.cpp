#include "face_engine.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>

#include <opencv2/imgproc.hpp>

namespace af {

static const std::array<cv::Point2f, 5> kArcfaceDst = {{
    {38.2946f, 51.6963f}, {73.5318f, 51.5014f}, {56.0252f, 71.7366f},
    {41.5493f, 92.3655f}, {70.7299f, 92.2041f}}};

cv::Mat estimate_similarity(const std::array<cv::Point2f, 5>& src, const std::array<cv::Point2f, 5>& dst) {
    const int n = 5;
    double msx = 0, msy = 0, mdx = 0, mdy = 0;
    for (int i = 0; i < n; ++i) { msx += src[i].x; msy += src[i].y; mdx += dst[i].x; mdy += dst[i].y; }
    msx /= n; msy /= n; mdx /= n; mdy /= n;
    double num_a = 0, num_b = 0, den = 0;
    for (int i = 0; i < n; ++i) {
        double sx = src[i].x - msx, sy = src[i].y - msy, dx = dst[i].x - mdx, dy = dst[i].y - mdy;
        num_a += sx * dx + sy * dy;
        num_b += sx * dy - sy * dx;
        den += sx * sx + sy * sy;
    }
    double a = num_a / den, b = num_b / den;
    double tx = mdx - (a * msx - b * msy);
    double ty = mdy - (b * msx + a * msy);
    cv::Mat M = (cv::Mat_<double>(2, 3) << a, -b, tx, b, a, ty);
    return M;
}

FaceEngine::FaceEngine(const std::string& det_model, const std::string& rec_model, cv::Size det_size,
                       float det_thresh, float nms_thresh, bool use_cuda)
    : det_(det_model, use_cuda), rec_(rec_model, use_cuda), det_size_(det_size),
      det_thresh_(det_thresh), nms_thresh_(nms_thresh) {}

namespace {
struct Cand { float x1, y1, x2, y2, score; float kp[10]; };
}

void FaceEngine::detect(const cv::Mat& img, std::vector<Face>& out) {
    const int inW = det_size_.width, inH = det_size_.height;
    // --- letterbox into det_size, top-left aligned (same as scrfd.detect) ---
    double im_ratio = (double)img.rows / img.cols;
    double model_ratio = (double)inH / inW;
    int new_h, new_w;
    if (im_ratio > model_ratio) { new_h = inH; new_w = (int)(new_h / im_ratio); }
    else { new_w = inW; new_h = (int)(new_w * im_ratio); }
    float det_scale = (float)new_h / img.rows;
    cv::Mat resized, det_img = cv::Mat::zeros(inH, inW, CV_8UC3);
    cv::resize(img, resized, cv::Size(new_w, new_h));
    resized.copyTo(det_img(cv::Rect(0, 0, new_w, new_h)));

    // --- blob: (x-127.5)/128, RGB, NCHW ---
    std::vector<float> blob(3 * inH * inW);
    for (int y = 0; y < inH; ++y) {
        const uchar* p = det_img.ptr<uchar>(y);
        for (int x = 0; x < inW; ++x) {
            blob[0 * inH * inW + y * inW + x] = (p[x * 3 + 2] - 127.5f) / 128.f;  // R
            blob[1 * inH * inW + y * inW + x] = (p[x * 3 + 1] - 127.5f) / 128.f;  // G
            blob[2 * inH * inW + y * inW + x] = (p[x * 3 + 0] - 127.5f) / 128.f;  // B
        }
    }
    auto outs = det_.run(blob.data(), {1, 3, inH, inW});

    const int fmc = 3;
    const int strides[3] = {8, 16, 32};
    const int num_anchors = 2;
    std::vector<Cand> cands;
    for (int idx = 0; idx < fmc; ++idx) {
        const int stride = strides[idx];
        const float* scores = outs[idx].GetTensorData<float>();
        const float* bbox = outs[idx + fmc].GetTensorData<float>();
        const float* kps = outs[idx + fmc * 2].GetTensorData<float>();
        const int h = inH / stride, w = inW / stride;
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int a = 0; a < num_anchors; ++a) {
                    int k = (y * w + x) * num_anchors + a;
                    if (scores[k] < det_thresh_) continue;
                    float cx = (float)x * stride, cy = (float)y * stride;
                    Cand c;
                    c.score = scores[k];
                    c.x1 = (cx - bbox[k * 4 + 0] * stride) / det_scale;
                    c.y1 = (cy - bbox[k * 4 + 1] * stride) / det_scale;
                    c.x2 = (cx + bbox[k * 4 + 2] * stride) / det_scale;
                    c.y2 = (cy + bbox[k * 4 + 3] * stride) / det_scale;
                    for (int j = 0; j < 5; ++j) {
                        c.kp[2 * j] = (cx + kps[k * 10 + 2 * j] * stride) / det_scale;
                        c.kp[2 * j + 1] = (cy + kps[k * 10 + 2 * j + 1] * stride) / det_scale;
                    }
                    cands.push_back(c);
                }
    }
    // --- sort by score (desc) + NMS (insightface's +1 pixel convention) ---
    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) { return a.score > b.score; });
    std::vector<int> order(cands.size());
    std::iota(order.begin(), order.end(), 0);
    std::vector<int> keep;
    while (!order.empty()) {
        int i = order[0];
        keep.push_back(i);
        std::vector<int> rest;
        float ai = (cands[i].x2 - cands[i].x1 + 1) * (cands[i].y2 - cands[i].y1 + 1);
        for (size_t q = 1; q < order.size(); ++q) {
            int j = order[q];
            float xx1 = std::max(cands[i].x1, cands[j].x1), yy1 = std::max(cands[i].y1, cands[j].y1);
            float xx2 = std::min(cands[i].x2, cands[j].x2), yy2 = std::min(cands[i].y2, cands[j].y2);
            float w = std::max(0.f, xx2 - xx1 + 1), hh = std::max(0.f, yy2 - yy1 + 1);
            float inter = w * hh;
            float aj = (cands[j].x2 - cands[j].x1 + 1) * (cands[j].y2 - cands[j].y1 + 1);
            float ovr = inter / (ai + aj - inter);
            if (ovr <= nms_thresh_) rest.push_back(j);
        }
        order.swap(rest);
    }
    for (int i : keep) {
        Face f;
        f.bbox = {cands[i].x1, cands[i].y1, cands[i].x2, cands[i].y2};
        f.det_score = cands[i].score;
        for (int j = 0; j < 5; ++j) f.kps[j] = {cands[i].kp[2 * j], cands[i].kp[2 * j + 1]};
        out.push_back(std::move(f));
    }
}

std::vector<float> FaceEngine::embed(const cv::Mat& img, const std::array<cv::Point2f, 5>& kps) {
    cv::Mat M = estimate_similarity(kps, kArcfaceDst);
    cv::Mat aimg;
    cv::warpAffine(img, aimg, M, cv::Size(112, 112), cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    std::vector<float> blob(3 * 112 * 112);
    for (int y = 0; y < 112; ++y) {
        const uchar* p = aimg.ptr<uchar>(y);
        for (int x = 0; x < 112; ++x) {
            blob[0 * 12544 + y * 112 + x] = (p[x * 3 + 2] - 127.5f) / 127.5f;
            blob[1 * 12544 + y * 112 + x] = (p[x * 3 + 1] - 127.5f) / 127.5f;
            blob[2 * 12544 + y * 112 + x] = (p[x * 3 + 0] - 127.5f) / 127.5f;
        }
    }
    auto outs = rec_.run(blob.data(), {1, 3, 112, 112});
    const float* e = outs[0].GetTensorData<float>();
    size_t n = outs[0].GetTensorTypeAndShapeInfo().GetElementCount();
    std::vector<float> v(e, e + n);
    double norm = 0;
    for (float x : v) norm += (double)x * x;
    norm = std::sqrt(norm);
    for (auto& x : v) x = (float)(x / norm);
    return v;
}

std::vector<Face> FaceEngine::detect_faces(const cv::Mat& bgr) {
    std::vector<Face> faces;
    detect(bgr, faces);
    return faces;
}

std::vector<Face> FaceEngine::get(const cv::Mat& bgr) {
    std::vector<Face> faces = detect_faces(bgr);
    for (auto& f : faces) f.normed_embedding = embed(bgr, f.kps);
    return faces;
}

}  // namespace af
