// hud.hpp - on-screen interface (port of the HUD section of attendance_liveness.py)
#pragma once
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "attendance.hpp"
#include "tracker.hpp"

namespace af {

struct FaceItem {
    Box box{};
    std::string label;
    cv::Scalar color;
    std::string name;
    std::string state;   // "CHECKING" | "LIVE" | "SPOOF"
    std::string tag;
    double score = 0;    // match score
    double real = 0;     // rolling "real" probability
    bool known = false;
};

extern const cv::Scalar GREEN_BGR, RED_BGR, AMBER_BGR;

double wall_clock_seconds();   // time.time() equivalent

void draw_hud(cv::Mat& frame, const std::vector<FaceItem>& items, double fps,
              const AttendanceManager& attendance, double started_at, double splash_seconds);

}  // namespace af
