// tracker.hpp - tiny IoU-based face tracker (port of tracker.py)
#pragma once
#include <algorithm>
#include <array>
#include <functional>
#include <deque>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <vector>

namespace af {

using Box = std::array<int, 4>;  // x1,y1,x2,y2

inline double box_iou(const Box& a, const Box& b) {
    int ix1 = std::max(a[0], b[0]), iy1 = std::max(a[1], b[1]);
    int ix2 = std::min(a[2], b[2]), iy2 = std::min(a[3], b[3]);
    double inter = (double)std::max(0, ix2 - ix1) * std::max(0, iy2 - iy1);
    double uni = (double)(a[2] - a[0]) * (a[3] - a[1]) + (double)(b[2] - b[0]) * (b[3] - b[1]) - inter;
    return uni > 0 ? inter / uni : 0.0;
}

// The Python Track had a free-form dict "state"; here the keys used by
// liveness.py / attendance_liveness.py are typed fields.
struct Track {
    int id = 0;
    Box box{};
    int missed = 0;
    // liveness.py
    std::deque<double> real_probs;                    // "real_probs" (maxlen 15)
    // attendance_liveness.py
    std::deque<std::pair<double, double>> ps;         // "ps": (paper, screen) (maxlen 15)
    std::deque<std::string> ids;                      // "ids": name or "" for None (maxlen IDENTITY_FRAMES) - one entry per FRESH embedding
    std::string verdict;                              // "" | "LIVE" | "SPOOF"
    int streak = 0;
    std::string kind;                                 // "PRINTED PHOTO" | "PHONE/SCREEN"
    // Pi optimisation: result of the last (expensive) ArcFace embedding, reused between re-verifications.
    bool emb_valid = false;
    bool emb_known = false;
    std::string emb_name;                             // matched name when emb_known
    double emb_score = 0;                             // best match score of the last embedding
    int since_embed = 0;                              // processed frames since the last embedding
    Box emb_box{};                                    // face box when the embedding was computed
};
using TrackPtr = std::shared_ptr<Track>;

class SimpleTracker {
public:
    explicit SimpleTracker(double iou_threshold = 0.35, int max_missed = 10)
        : iou_threshold_(iou_threshold), max_missed_(max_missed) {}

    // boxes: list of (x1,y1,x2,y2). Returns a Track per box, same order.
    std::vector<TrackPtr> update(const std::vector<Box>& boxes) {
        std::set<int> unmatched;
        for (auto& kv : tracks_) unmatched.insert(kv.first);
        std::vector<TrackPtr> result(boxes.size());

        std::vector<std::tuple<double, int, int>> pairs;
        for (size_t i = 0; i < boxes.size(); ++i)
            for (int t : unmatched) pairs.emplace_back(box_iou(boxes[i], tracks_[t]->box), (int)i, t);
        std::sort(pairs.begin(), pairs.end(), std::greater<>());  // same order as sorted(..., reverse=True)

        std::set<int> used;
        for (auto& [score, i, t] : pairs) {
            if (score < iou_threshold_) break;
            if (used.count(i) || !unmatched.count(t)) continue;
            tracks_[t]->box = boxes[i];
            tracks_[t]->missed = 0;
            result[i] = tracks_[t];
            used.insert(i);
            unmatched.erase(t);
        }
        for (size_t i = 0; i < boxes.size(); ++i) {
            if (!result[i]) {
                auto tr = std::make_shared<Track>();
                tr->id = next_id_++;
                tr->box = boxes[i];
                tracks_[tr->id] = tr;
                result[i] = tr;
            }
        }
        for (int t : unmatched) {
            if (++tracks_[t]->missed > max_missed_) tracks_.erase(t);
        }
        return result;
    }

private:
    double iou_threshold_;
    int max_missed_;
    std::map<int, TrackPtr> tracks_;
    int next_id_ = 1;
};

}  // namespace af
