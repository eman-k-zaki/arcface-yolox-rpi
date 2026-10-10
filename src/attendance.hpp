// attendance.hpp - CSV audit log + attendance sessions (port of the logging half of attendance_liveness.py)
#pragma once
#include <array>
#include <map>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include "common.hpp"

namespace af {

extern const std::string LS_COL;   // "Live Status"
using PKey = std::pair<std::string, std::string>;               // (name, live_status)
using RowKey = std::tuple<std::string, std::string, std::string>;  // (name, date, entry_time)

void warn_locked(const std::string& path);
// Upgrade an old CSV by appending a column. Throws std::runtime_error if the file is locked.
void ensure_column(const std::string& path, const std::string& col, const std::string& def = "N/A");

// ---------------- master_recognition_log.csv ----------------
struct AuditRow {
    std::string name;
    double confidence;
    std::string time, date, day, bbox, frame, live_status;
};
extern const std::vector<std::string> AUDIT_COLUMNS;

class AuditLog {
public:
    AuditLog(std::string path, double cooldown_seconds) : path_(std::move(path)), cooldown_(cooldown_seconds) {}
    void init();
    void log(const std::string& name, double score, const std::array<int, 4>& bbox, int frame_number,
             const TimePoint& now, const std::string& live_status);
    std::vector<AuditRow> read_rows() const;
    const std::string& path() const { return path_; }

private:
    std::string path_;
    double cooldown_;
    std::map<PKey, TimePoint> last_;
};

// ---------------- attendance.csv / attendance_details.csv ----------------
struct PersonState {
    std::string status;               // "confirming" | "present"
    int confirmation_count = 0;
    double confirm_score_sum = 0;
    TimePoint first_seen, last_seen;
    std::optional<TimePoint> entry_time;
    std::optional<RowKey> csv_row_key;
    bool temporarily_lost = false;
    double present_score_sum = 0;
    int present_score_count = 0;
};

class AttendanceManager {
public:
    AttendanceManager(std::string csv_path, std::string details_csv_path, int entry_confirmation_frames,
                      double leave_timeout);
    void process_recognized_people(const std::map<PKey, double>& recognized_scores, const TimePoint& now);
    void check_for_exits(const std::map<PKey, double>& recognized_keys, const TimePoint& now);
    void close_all();
    const std::map<PKey, PersonState>& active_people() const { return active_; }

private:
    struct PendingExit { RowKey row_key; TimePoint exit_dt; std::string ls; std::optional<double> avg; };
    void init_csv();
    void init_details_csv();
    void load_open_records();
    std::optional<RowKey> record_entry(const std::string& name, const TimePoint& dt, const std::string& ls);
    bool record_exit(const RowKey& row_key, const TimePoint& exit_dt, const std::string& ls);
    void record_details_entry(const RowKey& row_key, double entry_accuracy, int frames, const std::string& ls);
    void update_details_avg(const RowKey& row_key, double avg_accuracy);
    void flush_pending();
    void finalize_exit(const PKey& key, const PersonState& p, const TimePoint& exit_dt);

    std::string csv_path_, details_path_;
    int entry_frames_;
    double leave_timeout_;
    std::map<PKey, PersonState> active_;
    std::vector<PendingExit> pending_;
};

}  // namespace af
