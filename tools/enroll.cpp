// enroll.cpp - build face_gallery.bin from the Known_faces/<Person>/*.jpg folders
// (replaces the Python gallery builder; uses the same detector/recogniser as the app).
//
//   enroll --faces Known_faces --models models --out face_gallery.bin [--dump embeddings.json]
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <iostream>
#include <map>

#include <opencv2/imgcodecs.hpp>

#include "../src/face_engine.hpp"
#include "../src/gallery.hpp"

namespace fs = std::filesystem;

int main(int argc, char** argv) {
    std::string faces_dir = "Known_faces", models = "models", out = "face_gallery.bin", dump;
    int det = 320;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? std::string(argv[++i]) : std::string(); };
        if (a == "--faces") faces_dir = next();
        else if (a == "--models") models = next();
        else if (a == "--out") out = next();
        else if (a == "--dump") dump = next();
        else if (a == "--det-size") det = std::stoi(next());
        else { std::cerr << "unknown option " << a << "\n"; return 2; }
    }
    try {
        af::FaceEngine engine((fs::path(models) / "det_10g.onnx").string(),
                              (fs::path(models) / "w600k_r50.onnx").string(), {det, det});
        af::Gallery gallery;
        std::string json = "{";
        std::vector<fs::path> people;
        for (auto& e : fs::directory_iterator(faces_dir))
            if (e.is_directory()) people.push_back(e.path());
        std::sort(people.begin(), people.end());
        for (auto& pdir : people) {
            std::vector<fs::path> imgs;
            for (auto& e : fs::directory_iterator(pdir)) if (e.is_regular_file()) imgs.push_back(e.path());
            std::sort(imgs.begin(), imgs.end());
            af::PersonEmbeddings pe; pe.cols = 512;
            for (auto& ip : imgs) {
                cv::Mat img = cv::imread(ip.string());
                if (img.empty()) { std::cout << "Could not read: " << ip << "\n"; continue; }
                auto faces = engine.get(img);
                if (faces.empty()) { std::cout << "No face found in: " << ip << "\n"; continue; }
                const auto& f = faces[0];
                pe.data.insert(pe.data.end(), f.normed_embedding.begin(), f.normed_embedding.end());
                pe.rows++;
                std::cout << "Loaded: " << pdir.filename().string() << " - " << ip.filename().string()
                          << "  (faces in image: " << faces.size() << ")\n";
                if (!dump.empty()) {
                    char b[160];
                    std::snprintf(b, sizeof b, "%s\"%s/%s\":{\"bbox\":[%.3f,%.3f,%.3f,%.3f],\"emb\":[",
                                  json.size() > 1 ? "," : "", pdir.filename().string().c_str(),
                                  ip.filename().string().c_str(), f.bbox[0], f.bbox[1], f.bbox[2], f.bbox[3]);
                    json += b;
                    for (size_t k = 0; k < f.normed_embedding.size(); ++k) {
                        std::snprintf(b, sizeof b, "%s%.8g", k ? "," : "", f.normed_embedding[k]);
                        json += b;
                    }
                    json += "]}";
                }
            }
            if (pe.rows) gallery[pdir.filename().string()] = std::move(pe);
        }
        if (gallery.empty()) { std::cerr << "ERROR: no faces enrolled from " << faces_dir << "\n"; return 1; }
        af::save_gallery(out, gallery);
        std::cout << "Saved " << out << " with " << gallery.size() << " people.\n";
        if (!dump.empty()) { std::ofstream(dump) << json << "}"; }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
