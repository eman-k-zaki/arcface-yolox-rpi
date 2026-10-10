#include "attendance.hpp"

#include <algorithm>
#include <filesystem>
#include <stdexcept>

namespace fs = std::filesystem;

namespace af {

const std::string LS_COL = "Live Status";
const std::vector<std::string> AUDIT_COLUMNS = {"Name", "Confidence (%)", "Time", "Date", "Day",
                                                "Bounding Box (x1,y1,x2,y2)", "Frame #", LS_COL};

static std::map<std::string, double> g_last_lock_warning;
static double wall_seconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}
static std::string base_name(const std::string& p) { return fs::path(p).filename().string(); }

void warn_locked(const std::string& path) {
    // Windows locks a file that is open in Excel -> writes fail. Warn (throttled), never crash.
    double now = wall_seconds();
    if (now - g_last_lock_warning[path] > 10) {
        g_last_lock_warning[path] = now;
        log_line("[WARN] Cannot write '" + base_name(path) + "' - is it open in Excel? Close it; the system will retry.");
    }
}

void ensure_column(const std::string& path, const std::string& col, const std::string& def) {
    if (!fs::is_regular_file(path)) return;
    std::vector<CsvRow> rows;
    if (!csv_read_file(path, rows)) return;
    if (rows.empty() || std::find(rows[0].begin(), rows[0].end(), col) != rows[0].end()) return;
    rows[0].push_back(col);
    for (size_t i = 1; i < rows.size(); ++i) rows[i].push_back(def);
    if (!csv_write_file(path, rows))
        throw std::runtime_error("Close '" + base_name(path) + "' (it is open in Excel) and run again.");
}

// ------------------------------- AuditLog -------------------------------
void AuditLog::init() {
    if (!fs::is_regular_file(path_)) csv_write_file(path_, {AUDIT_COLUMNS});
    ensure_column(path_, LS_COL);
}

void AuditLog::log(const std::string& name, double score, const std::array<int, 4>& b, int frame_number,
                   const TimePoint& now, const std::string& ls) {
    PKey key{name, ls};
    auto it = last_.find(key);
    if (it != last_.end() && seconds_between(it->second, now) < cooldown_) return;
    last_[key] = now;
    CsvRow row = {name, py_repr(py_round(score * 100, 2)), fmt_time(now, "%H:%M:%S"), fmt_time(now, "%Y-%m-%d"),
                  fmt_time(now, "%A"),
                  std::to_string(b[0]) + "," + std::to_string(b[1]) + "," + std::to_string(b[2]) + "," + std::to_string(b[3]),
                  std::to_string(frame_number), ls};
    if (!csv_append_row(path_, row)) warn_locked(path_);
}

std::vector<AuditRow> AuditLog::read_rows() const {
    std::vector<AuditRow> out;
    std::vector<CsvRow> rows;
    if (!csv_read_file(path_, rows)) return out;
    for (size_t i = 1; i < rows.size(); ++i) {
        const auto& r = rows[i];
        if (r.size() < 7) continue;
        AuditRow a;
        a.name = r[0];
        a.confidence = std::strtod(r[1].c_str(), nullptr);
        a.time = r[2]; a.date = r[3]; a.day = r[4]; a.bbox = r[5]; a.frame = r[6];
        a.live_status = r.size() > 7 ? r[7] : "N/A";
        out.push_back(std::move(a));
    }
    return out;
}

// ------------------------------- AttendanceManager -------------------------------
AttendanceManager::AttendanceManager(std::string csv_path, std::string details_csv_path,
                                     int entry_confirmation_frames, double leave_timeout)
    : csv_path_(std::move(csv_path)), details_path_(std::move(details_csv_path)),
      entry_frames_(entry_confirmation_frames), leave_timeout_(leave_timeout) {
    init_csv();
    init_details_csv();
    ensure_column(csv_path_, LS_COL);
    ensure_column(details_path_, LS_COL);
    load_open_records();
}

void AttendanceManager::init_csv() {
    if (!fs::is_regular_file(csv_path_)) csv_write_file(csv_path_, {{"Name", "Date", "Entry Time", "Exit Time", LS_COL}});
}

void AttendanceManager::init_details_csv() {
    if (!fs::is_regular_file(details_path_))
        csv_write_file(details_path_, {{"Name", "Date", "Entry Time", "Entry Accuracy (%)", "Confirmation Frames",
                                        "Avg Accuracy While Present (%)", LS_COL}});
}

void AttendanceManager::load_open_records() {
    std::vector<CsvRow> rows;
    if (!csv_read_file(csv_path_, rows)) return;
    TimePoint now = now_tp();
    std::string today = fmt_time(now, "%Y-%m-%d");
    for (size_t i = 1; i < rows.size(); ++i) {
        const auto& r = rows[i];
        if (r.size() < 5) continue;
        const std::string &name = r[0], &date = r[1], &entry = r[2], &exit_s = r[3], &ls = r[4];
        if (date == today && exit_s.empty()) {
            PersonState p;
            p.status = "present";
            p.confirmation_count = entry_frames_;
            p.first_seen = p.last_seen = now;
            p.entry_time = now;
            p.csv_row_key = RowKey{name, date, entry};
            active_[{name, ls}] = p;
            log_line("[RESTORED] " + name + " [" + ls + "] - resuming session opened at " + entry);
        }
    }
}

std::optional<RowKey> AttendanceManager::record_entry(const std::string& name, const TimePoint& dt, const std::string& ls) {
    std::string date = fmt_time(dt, "%Y-%m-%d"), entry = fmt_time(dt, "%H:%M:%S");
    if (!csv_append_row(csv_path_, {name, date, entry, "", ls})) { warn_locked(csv_path_); return std::nullopt; }
    return RowKey{name, date, entry};
}

bool AttendanceManager::record_exit(const RowKey& row_key, const TimePoint& exit_dt, const std::string& ls) {
    const auto& [name, date, entry] = row_key;
    std::string exit_s = fmt_time(exit_dt, "%H:%M:%S");
    std::vector<CsvRow> rows;
    if (!csv_read_file(csv_path_, rows) || rows.empty()) { warn_locked(csv_path_); return false; }
    bool updated = false;
    for (size_t i = 1; i < rows.size(); ++i) {
        auto& r = rows[i];
        if (r.size() >= 4 && r[0] == name && r[1] == date && r[2] == entry && r[3].empty()) {
            r[3] = exit_s; updated = true; break;
        }
    }
    if (!updated) {
        log_line("[WARN] Could not find open row for " + name + " (" + date + " " + entry + "); appending fallback row.");
        rows.push_back({name, date, entry, exit_s, ls});
    }
    std::string tmp = csv_path_ + ".tmp";
    if (!csv_write_file(tmp, rows)) { warn_locked(csv_path_); return false; }
    std::error_code ec;
    fs::rename(tmp, csv_path_, ec);   // atomic swap: a crash mid-write can't corrupt history
    if (ec) { fs::remove(tmp, ec); warn_locked(csv_path_); return false; }
    return true;
}

void AttendanceManager::record_details_entry(const RowKey& row_key, double acc, int frames, const std::string& ls) {
    const auto& [name, date, entry] = row_key;
    if (!csv_append_row(details_path_, {name, date, entry, py_repr(py_round(acc, 2)), std::to_string(frames), "", ls}))
        warn_locked(details_path_);
}

void AttendanceManager::update_details_avg(const RowKey& row_key, double avg) {
    if (!fs::is_regular_file(details_path_)) return;
    const auto& [name, date, entry] = row_key;
    std::vector<CsvRow> rows;
    if (!csv_read_file(details_path_, rows) || rows.empty()) { warn_locked(details_path_); return; }
    for (size_t i = 1; i < rows.size(); ++i) {
        auto& r = rows[i];
        if (r.size() >= 6 && r[0] == name && r[1] == date && r[2] == entry) { r[5] = py_repr(py_round(avg, 2)); break; }
    }
    std::string tmp = details_path_ + ".tmp";
    if (!csv_write_file(tmp, rows)) { warn_locked(details_path_); return; }
    std::error_code ec;
    fs::rename(tmp, details_path_, ec);
    if (ec) { fs::remove(tmp, ec); warn_locked(details_path_); }
}

void AttendanceManager::process_recognized_people(const std::map<PKey, double>& scores, const TimePoint& now) {
    for (const auto& [key, score] : scores) {
        const auto& [name, ls] = key;
        std::string tag = name + " [" + ls + "]";
        auto it = active_.find(key);
        if (it == active_.end()) {
            PersonState p;
            p.status = "confirming";
            p.confirmation_count = 1;
            p.confirm_score_sum = score;
            p.first_seen = p.last_seen = now;
            active_[key] = p;
            log_line("[DETECTED] " + tag);
            continue;
        }
        PersonState& person = it->second;
        person.last_seen = now;
        if (person.status == "confirming") {
            person.confirmation_count += 1;
            person.confirm_score_sum += score;
            log_line("[CONFIRMING] " + tag + " - " + std::to_string(person.confirmation_count) + "/" + std::to_string(entry_frames_));
            if (person.confirmation_count >= entry_frames_) {
                double entry_accuracy = (person.confirm_score_sum / person.confirmation_count) * 100;
                auto row_key = record_entry(name, now, ls);
                if (!row_key) continue;   // file locked: stay "confirming" and retry on the next frame
                person.status = "present";
                person.entry_time = now;
                record_details_entry(*row_key, entry_accuracy, person.confirmation_count, ls);
                person.csv_row_key = row_key;
                person.present_score_sum = score;
                person.present_score_count = 1;
                char buf[32];
                std::snprintf(buf, sizeof buf, "%.1f", entry_accuracy);
                log_line("[ENTRY] " + tag + " - " + fmt_time(now, "%H:%M:%S") + " (accuracy " + buf + "%)");
                log_line("[ACTIVE] " + tag);
            }
        } else if (person.status == "present") {
            person.present_score_sum += score;
            person.present_score_count += 1;
            if (person.temporarily_lost) { person.temporarily_lost = false; log_line("[ACTIVE] " + tag); }
        }
    }
}

void AttendanceManager::flush_pending() {
    std::vector<PendingExit> remaining;
    for (auto& pe : pending_) {
        if (!record_exit(pe.row_key, pe.exit_dt, pe.ls)) { remaining.push_back(pe); continue; }
        if (pe.avg) update_details_avg(pe.row_key, *pe.avg);
    }
    pending_ = std::move(remaining);
}

void AttendanceManager::check_for_exits(const std::map<PKey, double>& recognized, const TimePoint& now) {
    if (!pending_.empty()) flush_pending();
    std::vector<PKey> keys;
    for (auto& kv : active_) keys.push_back(kv.first);
    for (const auto& key : keys) {
        if (recognized.count(key)) continue;   // just handled in process_recognized_people this frame
        std::string tag = key.first + " [" + key.second + "]";
        PersonState& person = active_[key];
        double elapsed = seconds_between(person.last_seen, now);
        if (person.status == "confirming") {
            // not certain any more -> start over; nothing was written yet
            log_line("[DISCARD] " + tag + " - lost before confirmation");
            active_.erase(key);
        } else if (person.status == "present") {
            if (!person.temporarily_lost) { person.temporarily_lost = true; log_line("[TEMPORARILY LOST] " + tag); }
            if (elapsed >= leave_timeout_) {
                finalize_exit(key, person, person.last_seen);
                active_.erase(key);
            }
        }
    }
}

void AttendanceManager::finalize_exit(const PKey& key, const PersonState& p, const TimePoint& exit_dt) {
    if (!p.csv_row_key) return;   // entry was never written, so there is nothing to close
    std::optional<double> avg;
    if (p.present_score_count > 0) avg = (p.present_score_sum / p.present_score_count) * 100;
    pending_.push_back({*p.csv_row_key, exit_dt, key.second, avg});
    flush_pending();
    log_line("[EXIT] " + key.first + " [" + key.second + "] - " + fmt_time(exit_dt, "%H:%M:%S"));
}

void AttendanceManager::close_all() {
    TimePoint now = now_tp();
    std::vector<PKey> keys;
    for (auto& kv : active_) keys.push_back(kv.first);
    for (auto& key : keys) {
        auto& person = active_[key];
        if (person.status == "present") finalize_exit(key, person, now);
    }
    active_.clear();
    int tries = 0;
    while (!pending_.empty() && tries < 3) {
        ++tries;
        std::cout << "\n" << pending_.size()
                  << " exit time(s) not saved - close attendance.csv in Excel, then press Enter... " << std::flush;
        std::string dummy;
        if (!std::getline(std::cin, dummy)) break;   // EOF (headless)
        flush_pending();
    }
    if (!pending_.empty()) {
        std::string s = "[WARN] " + std::to_string(pending_.size()) + " exit time(s) could NOT be saved: ";
        for (size_t i = 0; i < pending_.size(); ++i) {
            if (i) s += ", ";
            s += std::get<0>(pending_[i].row_key) + " " + std::get<2>(pending_[i].row_key);
        }
        log_line(s);
    }
}

}  // namespace af
