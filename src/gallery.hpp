// gallery.hpp - face gallery: name -> (N x 512) unit-length embeddings.
// File format "face_gallery.bin" (little endian):
//   magic "AFG1" | u32 n_people | per person: u32 name_len, name bytes, u32 rows, u32 cols, rows*cols float32
#pragma once
#include <cstdint>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace af {

struct PersonEmbeddings {
    std::uint32_t rows = 0, cols = 0;
    std::vector<float> data;  // rows*cols, row-major
};
using Gallery = std::map<std::string, PersonEmbeddings>;  // sorted by name

inline void save_gallery(const std::string& path, const Gallery& g) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot write " + path);
    auto w32 = [&](std::uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
    f.write("AFG1", 4);
    w32((std::uint32_t)g.size());
    for (auto& [name, p] : g) {
        w32((std::uint32_t)name.size());
        f.write(name.data(), (std::streamsize)name.size());
        w32(p.rows); w32(p.cols);
        f.write(reinterpret_cast<const char*>(p.data.data()), (std::streamsize)(p.data.size() * 4));
    }
}

inline Gallery load_gallery(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Cannot open gallery: " + path);
    char magic[4];
    f.read(magic, 4);
    if (std::string(magic, 4) != "AFG1") throw std::runtime_error("Bad gallery file: " + path);
    auto r32 = [&]() { std::uint32_t v = 0; f.read(reinterpret_cast<char*>(&v), 4); return v; };
    Gallery g;
    std::uint32_t n = r32();
    for (std::uint32_t i = 0; i < n; ++i) {
        std::uint32_t len = r32();
        std::string name(len, '\0');
        f.read(name.data(), len);
        PersonEmbeddings p;
        p.rows = r32(); p.cols = r32();
        p.data.resize((size_t)p.rows * p.cols);
        f.read(reinterpret_cast<char*>(p.data.data()), (std::streamsize)(p.data.size() * 4));
        if (!f) throw std::runtime_error("Truncated gallery file: " + path);
        g[name] = std::move(p);
    }
    return g;
}

// match_identity(): best person by max dot-product against that person's enrolled photos
inline std::pair<std::string, double> match_identity(const Gallery& g, const std::vector<float>& q) {
    std::string best; double best_score = -1.0;
    bool have = false;
    for (auto& [name, p] : g) {
        double person_best = -1e30;
        for (std::uint32_t r = 0; r < p.rows; ++r) {
            const float* v = p.data.data() + (size_t)r * p.cols;
            float s = 0;
            for (std::uint32_t c = 0; c < p.cols && c < q.size(); ++c) s += v[c] * q[c];
            if (s > person_best) person_best = s;
        }
        if (person_best > best_score) { best_score = person_best; best = name; have = true; }
    }
    return {have ? best : std::string(), best_score};   // empty name == None
}

}  // namespace af
