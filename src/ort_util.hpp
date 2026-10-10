// ort_util.hpp - thin wrapper over the ONNX Runtime C++ API.
// Pi tuning: ONE shared intra-op thread pool for every model (instead of one pool per session), so the
// 6 sessions (SCRFD, ArcFace, 2x MiniFASNet, YOLOX) never fight each other / the camera thread for the 4 cores.
#pragma once
#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace af {

// Number of compute threads. Override with env AF_THREADS=N (default: all cores, max 8).
inline int ort_threads() {
    static const int n = [] {
        int v = 0;
        if (const char* e = std::getenv("AF_THREADS")) v = std::atoi(e);
        if (v <= 0) v = (int)std::thread::hardware_concurrency();
        return std::clamp(v, 1, 8);
    }();
    return n;
}

inline Ort::Env& ort_env() {
    static Ort::ThreadingOptions tp = [] {
        Ort::ThreadingOptions t;
        t.SetGlobalIntraOpNumThreads(ort_threads());
        t.SetGlobalInterOpNumThreads(1);
        return t;
    }();
    static Ort::Env env(tp, ORT_LOGGING_LEVEL_ERROR, "arcface_live");
    return env;
}

// Session options shared by every model.
inline Ort::SessionOptions make_session_options(bool use_cuda = false) {
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    so.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);
    so.DisablePerSessionThreads();            // use the shared global pool from ort_env()
    if (use_cuda) {
        try {
            OrtCUDAProviderOptions cuda{};
            so.AppendExecutionProvider_CUDA(cuda);
        } catch (const std::exception&) {
            std::cerr << "[ort] CUDA provider unavailable, using CPU.\n";
        }
    }
    return so;
}

class OrtModel {
public:
    OrtModel(const std::filesystem::path& path, bool use_cuda = false) {
        if (!std::filesystem::exists(path))
            throw std::runtime_error("Model file not found: " + path.string() +
                                     "  (run scripts/install_pi.sh or scripts/get_models.sh)");
        Ort::SessionOptions so = make_session_options(use_cuda);
        // path.c_str() is wchar_t* on Windows and char* elsewhere == ORTCHAR_T
        session_ = std::make_unique<Ort::Session>(ort_env(), path.c_str(), so);
        Ort::AllocatorWithDefaultOptions alloc;
        for (size_t i = 0; i < session_->GetInputCount(); ++i)
            in_names_.push_back(session_->GetInputNameAllocated(i, alloc).get());
        for (size_t i = 0; i < session_->GetOutputCount(); ++i)
            out_names_.push_back(session_->GetOutputNameAllocated(i, alloc).get());
    }

    // Run with one float input tensor (NCHW). Returns all outputs.
    std::vector<Ort::Value> run(float* data, const std::vector<int64_t>& shape) {
        size_t n = 1;
        for (auto d : shape) n *= (size_t)d;
        Ort::MemoryInfo mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
        Ort::Value in = Ort::Value::CreateTensor<float>(mem, data, n, shape.data(), shape.size());
        std::vector<const char*> in_n{in_names_[0].c_str()}, out_n;
        for (auto& s : out_names_) out_n.push_back(s.c_str());
        return session_->Run(Ort::RunOptions{nullptr}, in_n.data(), &in, 1, out_n.data(), out_n.size());
    }

private:
    std::unique_ptr<Ort::Session> session_;
    std::vector<std::string> in_names_, out_names_;
};

}  // namespace af
