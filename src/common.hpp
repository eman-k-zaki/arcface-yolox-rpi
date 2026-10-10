// common.hpp - small helpers that reproduce Python behaviour (float repr, round,
// datetime formatting, timedelta printing, CSV reading/writing).
#pragma once
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace af {

using TimePoint = std::chrono::system_clock::time_point;
inline TimePoint now_tp() { return std::chrono::system_clock::now(); }
inline double seconds_between(const TimePoint& a, const TimePoint& b) {  // b - a
    return std::chrono::duration<double>(b - a).count();
}

inline std::tm to_local_tm(const TimePoint& tp) {
    std::time_t t = std::chrono::system_clock::to_time_t(tp);
    std::tm tmv{};
#ifdef _WIN32
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    return tmv;
}
// strftime wrapper (locale "C" => English day/month names, same as Python default)
inline std::string fmt_time(const TimePoint& tp, const char* fmt) {
    std::tm tmv = to_local_tm(tp);
    char buf[128];
    size_t n = std::strftime(buf, sizeof buf, fmt, &tmv);
    return std::string(buf, n);
}

// Python: str(float)  e.g. 70.0 -> "70.0", 63.45 -> "63.45"
inline std::string py_repr(double v) {
    char buf[64];
    auto r = std::to_chars(buf, buf + sizeof buf, v);
    std::string s(buf, r.ptr);
    if (s.find_first_of(".eEn") == std::string::npos) s += ".0";
    return s;
}
// Python: round(x, nd)
inline double py_round(double v, int nd) {
    char buf[64];
    std::snprintf(buf, sizeof buf, "%.*f", nd, v);
    return std::strtod(buf, nullptr);
}
// Python: str(datetime.timedelta(seconds=s)) for an integral number of seconds
inline std::string py_timedelta_str(long long total_seconds) {
    long long days = total_seconds / 86400;
    long long rem = total_seconds % 86400;
    if (rem < 0) { rem += 86400; days -= 1; }   // floor division like Python
    long long h = rem / 3600, m = (rem % 3600) / 60, s = rem % 60;
    char buf[64];
    std::snprintf(buf, sizeof buf, "%lld:%02lld:%02lld", h, m, s);
    std::string out;
    if (days != 0) {
        out = std::to_string(days) + (days == 1 || days == -1 ? " day, " : " days, ");
    }
    return out + buf;
}
// Parse "HH:MM:SS" to seconds since midnight (-1 on failure)
inline long long parse_hms(const std::string& s) {
    int h, m, sec;
    if (std::sscanf(s.c_str(), "%d:%d:%d", &h, &m, &sec) != 3) return -1;
    return h * 3600LL + m * 60LL + sec;
}

// ---------------- CSV (RFC 4180, QUOTE_MINIMAL, \r\n like Python's csv module) -------------
using CsvRow = std::vector<std::string>;

inline std::string csv_quote(const std::string& f) {
    if (f.find_first_of(",\"\r\n") == std::string::npos) return f;
    std::string o = "\"";
    for (char c : f) { if (c == '"') o += '"'; o += c; }
    return o + "\"";
}
inline void csv_write_row(std::ostream& os, const CsvRow& row) {
    for (size_t i = 0; i < row.size(); ++i) {
        if (i) os << ',';
        os << csv_quote(row[i]);
    }
    os << "\r\n";
}
inline std::vector<CsvRow> csv_parse(const std::string& text) {
    std::vector<CsvRow> rows;
    CsvRow row;
    std::string field;
    bool inq = false, any = false;
    size_t i = 0;
    if (text.size() >= 3 && (unsigned char)text[0] == 0xEF && (unsigned char)text[1] == 0xBB &&
        (unsigned char)text[2] == 0xBF) i = 3;  // UTF-8 BOM
    auto end_row = [&]() {
        if (any || !field.empty() || !row.empty()) {
            row.push_back(field);
            rows.push_back(row);
        }
        row.clear(); field.clear(); any = false;
    };
    for (; i < text.size(); ++i) {
        char c = text[i];
        if (inq) {
            if (c == '"') {
                if (i + 1 < text.size() && text[i + 1] == '"') { field += '"'; ++i; }
                else inq = false;
            } else field += c;
        } else if (c == '"') { inq = true; any = true; }
        else if (c == ',') { row.push_back(field); field.clear(); any = true; }
        else if (c == '\r') { if (i + 1 < text.size() && text[i + 1] == '\n') ++i; end_row(); }
        else if (c == '\n') end_row();
        else { field += c; any = true; }
    }
    end_row();
    return rows;
}
// Returns false when the file cannot be opened (missing / locked / no permission)
inline bool csv_read_file(const std::string& path, std::vector<CsvRow>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::stringstream ss;
    ss << f.rdbuf();
    out = csv_parse(ss.str());
    return true;
}
inline bool csv_write_file(const std::string& path, const std::vector<CsvRow>& rows) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    for (const auto& r : rows) csv_write_row(f, r);
    f.flush();
    return (bool)f;
}
inline bool csv_append_row(const std::string& path, const CsvRow& row) {
    std::ofstream f(path, std::ios::binary | std::ios::app);
    if (!f) return false;
    csv_write_row(f, row);
    f.flush();
    return (bool)f;
}

inline void log_line(const std::string& s) { std::cout << s << std::endl; }

}  // namespace af
