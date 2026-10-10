#include "hud.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include <opencv2/imgproc.hpp>

namespace af {

const cv::Scalar GREEN_BGR(0, 200, 0), RED_BGR(0, 0, 255), AMBER_BGR(0, 200, 255);
static const cv::Scalar WHITE(255, 255, 255), DARK(28, 28, 28), GRAY_BGR(150, 150, 150), ACCENT(255, 170, 40);
static const char* SYSTEM_TITLE = "SECURE ATTENDANCE";
static const int FONT = cv::FONT_HERSHEY_SIMPLEX;

double wall_clock_seconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

static void shade(cv::Mat& frame, cv::Point p1, cv::Point p2, const cv::Scalar& color = DARK, double alpha = 0.65) {
    int x1 = std::max(0, p1.x), y1 = std::max(0, p1.y);
    int x2 = std::min(frame.cols, p2.x), y2 = std::min(frame.rows, p2.y);
    if (x2 <= x1 || y2 <= y1) return;
    cv::Mat roi = frame(cv::Rect(x1, y1, x2 - x1, y2 - y1));
    cv::Mat overlay(roi.size(), roi.type(), color);
    cv::addWeighted(roi, 1 - alpha, overlay, alpha, 0, roi);
}

static void text(cv::Mat& f, const std::string& t, cv::Point org, double scale = 0.5, const cv::Scalar& c = WHITE, int thick = 1) {
    cv::putText(f, t, org, FONT, scale, c, thick, cv::LINE_AA);
}
static int text_w(const std::string& t, double scale = 0.5, int thick = 1) {
    int base = 0;
    return cv::getTextSize(t, FONT, scale, thick, &base).width;
}

static void brackets(cv::Mat& f, const Box& b, const cv::Scalar& color, int thick = 2) {
    int x1 = b[0], y1 = b[1], x2 = b[2], y2 = b[3];
    int L = std::max(12, (int)(std::min(x2 - x1, y2 - y1) * 0.22));
    const int corners[4][4] = {{x1, y1, 1, 1}, {x2, y1, -1, 1}, {x1, y2, 1, -1}, {x2, y2, -1, -1}};
    for (auto& c : corners) {
        cv::line(f, {c[0], c[1]}, {c[0] + c[2] * L, c[1]}, color, thick, cv::LINE_AA);
        cv::line(f, {c[0], c[1]}, {c[0], c[1] + c[3] * L}, color, thick, cv::LINE_AA);
    }
    cv::rectangle(f, {x1, y1}, {x2, y2}, color, 1, cv::LINE_AA);
}

static void face_overlay(cv::Mat& f, const FaceItem& it) {
    int x1 = it.box[0], y1 = it.box[1], x2 = it.box[2], y2 = it.box[3];
    const cv::Scalar& color = it.color;
    brackets(f, it.box, color);

    // name plate: [ name | status ]
    int nw = text_w(it.name, 0.55, 1), tw = text_w(it.tag, 0.45, 1);
    int ph = 24;
    int py2 = (y1 - 4 - ph >= 46) ? y1 - 4 : y1 + ph + 4;
    int py1 = py2 - ph;
    int w1 = nw + 16, w2 = tw + 16;
    cv::rectangle(f, {x1, py1}, {x1 + w1, py2}, DARK, -1);
    cv::rectangle(f, {x1 + w1, py1}, {x1 + w1 + w2, py2}, color, -1);
    text(f, it.name, {x1 + 8, py2 - 7}, 0.55, WHITE);
    text(f, it.tag, {x1 + w1 + 8, py2 - 8}, 0.45, it.state != "SPOOF" ? cv::Scalar(0, 0, 0) : WHITE);

    // match-confidence bar under the face
    int by = std::min(f.rows - 40, y2 + 8);
    int bw = std::max(60, x2 - x1);
    cv::rectangle(f, {x1, by}, {x1 + bw, by + 6}, cv::Scalar(70, 70, 70), -1);
    double frac = std::clamp(it.score, 0.0, 1.0);
    cv::rectangle(f, {x1, by}, {x1 + (int)(bw * frac), by + 6}, it.known ? color : GRAY_BGR, -1);
    char buf[96];
    std::snprintf(buf, sizeof buf, "match %.0f%%   real %.0f%%", frac * 100, std::clamp(it.real, 0.0, 1.0) * 100);
    text(f, buf, {x1, by + 20}, 0.42, WHITE);
}

void draw_hud(cv::Mat& frame, const std::vector<FaceItem>& items, double fps, const AttendanceManager& att,
              double started_at, double splash_seconds) {
    const int H = frame.rows, W = frame.cols;
    TimePoint now = now_tp();
    bool spoof_now = std::any_of(items.begin(), items.end(), [](const FaceItem& i) { return i.state == "SPOOF"; });

    for (auto& it : items) face_overlay(frame, it);

    // alert frame when a spoof attempt is on screen
    if (spoof_now && (int)(wall_clock_seconds() * 2) % 2 == 0)
        cv::rectangle(frame, {0, 0}, {W - 1, H - 1}, RED_BGR, 4);
    if (spoof_now) {
        std::string msg = "SPOOF DETECTED - NOT A LIVE PERSON";
        int mw = text_w(msg, 0.6, 2);
        shade(frame, {W / 2 - mw / 2 - 12, 54}, {W / 2 + mw / 2 + 12, 84}, RED_BGR, 0.8);
        text(frame, msg, {W / 2 - mw / 2, 75}, 0.6, WHITE, 2);
    }

    // top bar
    shade(frame, {0, 0}, {W, 42});
    cv::rectangle(frame, {0, 0}, {6, 42}, ACCENT, -1);
    text(frame, SYSTEM_TITLE, {16, 19}, 0.6, WHITE, 2);
    text(frame, "Face Recognition", {16, 35}, 0.4, GRAY_BGR);
    std::string clock = fmt_time(now, "%H:%M:%S"), date = fmt_time(now, "%a %d %b %Y");
    int cw = text_w(clock, 0.7, 2), dw = text_w(date, 0.4);
    text(frame, clock, {W - cw - 14, 20}, 0.7, WHITE, 2);
    text(frame, date, {W - dw - 14, 36}, 0.4, GRAY_BGR);

    // bottom bar: stats + legend
    int live_in = 0, spoof_in = 0;
    for (auto& [k, v] : att.active_people()) {
        if (v.status != "present") continue;
        (k.second == "LIVE" ? live_in : spoof_in)++;
    }
    shade(frame, {0, H - 30}, {W, H});
    char buf[64];
    std::snprintf(buf, sizeof buf, "FPS %4.1f", fps);
    text(frame, buf, {10, H - 10}, 0.45, WHITE);
    text(frame, "Faces " + std::to_string(items.size()), {82, H - 10}, 0.45, WHITE);
    text(frame, "Checked-in " + std::to_string(live_in), {150, H - 10}, 0.45, GREEN_BGR);
    text(frame, "Spoof alerts " + std::to_string(spoof_in), {258, H - 10}, 0.45, spoof_in ? RED_BGR : GRAY_BGR);
    int x = W - 230;
    const std::pair<const char*, cv::Scalar> legend[3] = {{"LIVE", GREEN_BGR}, {"SPOOF", RED_BGR}, {"CHECKING", AMBER_BGR}};
    for (auto& [lbl, col] : legend) {
        cv::circle(frame, {x, H - 15}, 5, col, -1, cv::LINE_AA);
        text(frame, lbl, {x + 9, H - 10}, 0.38, WHITE);
        x += text_w(lbl, 0.38) + 26;
    }

    // start-up splash
    double since = wall_clock_seconds() - started_at;
    if (since < splash_seconds) {
        double a = 0.75 * (1 - since / splash_seconds);
        shade(frame, {0, H / 2 - 36}, {W, H / 2 + 36}, DARK, a + 0.15);
        std::string t1 = "SYSTEM READY", t2 = "Look at the camera to check in";
        text(frame, t1, {W / 2 - text_w(t1, 0.9, 2) / 2, H / 2 - 4}, 0.9, WHITE, 2);
        text(frame, t2, {W / 2 - text_w(t2, 0.5) / 2, H / 2 + 22}, 0.5, ACCENT);
    }
}

}  // namespace af
