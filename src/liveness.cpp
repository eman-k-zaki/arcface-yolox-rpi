#include "liveness.hpp"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <numeric>
#include <stdexcept>

#include <opencv2/imgproc.hpp>

namespace fs = std::filesystem;

namespace af {

MiniFASNetEnsemble::MiniFASNetEnsemble(const std::string& models_dir, bool use_cuda) {
    std::vector<std::string> files;
    if (fs::is_directory(models_dir))
        for (auto& e : fs::directory_iterator(models_dir))
            if (e.path().extension() == ".onnx") files.push_back(e.path().filename().string());
    std::sort(files.begin(), files.end());
    if (files.empty()) throw std::runtime_error("No .onnx anti-spoof models found in " + models_dir);
    for (auto& f : files) {
        std::string head = f.substr(0, f.find('_'));
        double scale = (head == "4") ? 4.0 : std::stod(head);   // "2.7_80x80_..." -> 2.7
        models_.push_back({scale, std::make_unique<OrtModel>(fs::path(models_dir) / f, use_cuda)});
    }
}

bool MiniFASNetEnsemble::crop(const cv::Mat& frame, const Box& box, double scale, cv::Mat& out) const {
    const int H = frame.rows, W = frame.cols;
    double x1 = box[0], y1 = box[1], x2 = box[2], y2 = box[3];
    double bw = x2 - x1, bh = y2 - y1;
    if (bw <= 0 || bh <= 0) return false;
    scale = std::min({(H - 1) / bh, (W - 1) / bw, scale});
    double nw = bw * scale, nh = bh * scale;
    double cx = x1 + bw / 2, cy = y1 + bh / 2;
    double l = cx - nw / 2, t = cy - nh / 2, r = cx + nw / 2, b = cy + nh / 2;
    if (l < 0) { r -= l; l = 0; }
    if (t < 0) { b -= t; t = 0; }
    if (r > W - 1) { l -= r - W + 1; r = W - 1; }
    if (b > H - 1) { t -= b - H + 1; b = H - 1; }
    // Python int() truncates toward zero; slicing frame[int(t):int(b)+1, int(l):int(r)+1]
    int ti = (int)t, bi = (int)b + 1, li = (int)l, ri = (int)r + 1;
    ti = std::max(0, ti); li = std::max(0, li);
    bi = std::min(H, bi); ri = std::min(W, ri);
    if (bi <= ti || ri <= li) return false;
    cv::resize(frame(cv::Rect(li, ti, ri - li, bi - ti)), out, input_size_);  // INTER_LINEAR
    return true;
}

std::array<double, 3> MiniFASNetEnsemble::predict(const cv::Mat& frame, const Box& box) {
    std::array<double, 3> total{0, 0, 0};
    int used = 0;
    for (auto& m : models_) {
        cv::Mat face;
        if (!crop(frame, box, m.scale, face)) continue;
        // BGR, CHW, float32, no normalisation (exactly like liveness.py)
        std::vector<float> x(3 * 80 * 80);
        for (int y = 0; y < 80; ++y) {
            const uchar* p = face.ptr<uchar>(y);
            for (int xx = 0; xx < 80; ++xx)
                for (int c = 0; c < 3; ++c) x[c * 6400 + y * 80 + xx] = (float)p[xx * 3 + c];
        }
        auto outs = m.net->run(x.data(), {1, 3, 80, 80});
        const float* raw = outs[0].GetTensorData<float>();
        double mx = std::max({raw[0], raw[1], raw[2]});
        double e[3], sum = 0;
        for (int i = 0; i < 3; ++i) { e[i] = std::exp(raw[i] - mx); sum += e[i]; }
        for (int i = 0; i < 3; ++i) total[i] += e[i] / sum;
        ++used;
    }
    if (!used) return {0.0, 0.0, 0.0};
    for (auto& v : total) v /= used;
    return total;
}

LivenessResult LivenessDetector::update(Track& track, const cv::Mat& frame, const Box& box) {
    auto s = model_.predict(frame, box);
    track.real_probs.push_back(s[1]);
    if ((int)track.real_probs.size() > HISTORY_LEN) track.real_probs.pop_front();
    double avg = std::accumulate(track.real_probs.begin(), track.real_probs.end(), 0.0) / track.real_probs.size();
    LivenessResult r;
    r.paper = s[0]; r.real = s[1]; r.screen = s[2];
    r.score = avg;
    if ((int)track.real_probs.size() < MIN_FRAMES_TO_DECIDE) r.state = "ANALYZING";
    else r.state = avg >= REAL_PROB_THRESHOLD ? "REAL" : "SPOOF";
    return r;
}

}  // namespace af
