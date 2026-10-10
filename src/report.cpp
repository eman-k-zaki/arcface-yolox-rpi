#include "report.hpp"

#include <algorithm>
#include <filesystem>
#include <map>
#include <optional>

#include "attendance.hpp"
#include "common.hpp"
#include "xlsx.hpp"

namespace af {
namespace {

size_t u8len(const std::string& s) {
    size_t n = 0;
    for (unsigned char c : s) if ((c & 0xC0) != 0x80) ++n;
    return n;
}

struct Details { std::optional<double> entry_accuracy; std::string frames; std::optional<double> avg_accuracy; };

std::vector<CsvRow> read_attendance_rows(const std::string& path) {
    std::vector<CsvRow> rows, out;
    if (!csv_read_file(path, rows)) return out;
    for (size_t i = 1; i < rows.size(); ++i) {
        CsvRow r = rows[i];
        r.resize(5);   // Name, Date, Entry, Exit, Live Status
        out.push_back(std::move(r));
    }
    return out;
}

std::map<RowKey, Details> read_details(const std::string& path) {
    std::map<RowKey, Details> m;
    std::vector<CsvRow> rows;
    if (!csv_read_file(path, rows)) return m;
    for (size_t i = 1; i < rows.size(); ++i) {
        const auto& r = rows[i];
        if (r.size() < 6) continue;
        Details d;
        if (!r[3].empty()) d.entry_accuracy = std::strtod(r[3].c_str(), nullptr);
        d.frames = r[4];
        if (!r[5].empty()) d.avg_accuracy = std::strtod(r[5].c_str(), nullptr);
        m[RowKey{r[0], r[1], r[2]}] = d;
    }
    return m;
}

std::string duration_str(const std::string& entry, const std::string& exit_s) {
    long long a = parse_hms(entry), b = parse_hms(exit_s);
    if (a < 0 || b < 0) return "N/A";
    return py_timedelta_str(b - a);
}

void autosize(XSheet& sh, const std::vector<std::string>& headers) {
    sh.col_widths.assign(headers.size(), 0);
    for (size_t c = 0; c < headers.size(); ++c) {
        size_t mx = u8len(headers[c]);
        for (size_t r = 1; r < sh.rows.size(); ++r)
            if (c < sh.rows[r].size()) mx = std::max(mx, u8len(sh.rows[r][c].text));
        sh.col_widths[c] = (double)(mx + 4);
    }
}

XSheet make_sheet(const std::string& name, const std::vector<std::string>& headers) {
    XSheet sh;
    sh.name = name;
    std::vector<XCell> h;
    for (auto& t : headers) h.push_back(XCell::str(t, XS_HEADER));
    sh.rows.push_back(h);
    return sh;
}

XCell num1(double v) { return XCell::num(py_repr(py_round(v, 1))); }

XSheet build_attendance_sheet(const std::vector<CsvRow>& rows, const std::map<RowKey, Details>& details) {
    std::vector<std::string> headers = {"Name", "Accuracy (%)", "Entrance Time", "Leaving Time", "Confirmed Via",
                                        "Date", "Duration", "Avg Accuracy While Present (%)", LS_COL};
    XSheet ws = make_sheet("Attendance", headers);
    for (const auto& r : rows) {
        const std::string &name = r[0], &date = r[1], &entry = r[2], &exit_s = r[3], &ls = r[4];
        Details d;
        auto it = details.find(RowKey{name, date, entry});
        if (it != details.end()) d = it->second;
        bool still = exit_s.empty();
        std::string leaving = still ? "Still Present" : exit_s;
        std::string duration = still ? "Ongoing" : duration_str(entry, exit_s);
        std::string via = !d.frames.empty() ? "Face Recognition (" + d.frames + " consecutive frames)"
                                            : "Face Recognition (restored after restart)";
        int fill = !d.entry_accuracy ? XS_GRAY : *d.entry_accuracy >= 80 ? XS_GREEN : *d.entry_accuracy >= 65 ? XS_AMBER : XS_RED;
        std::vector<XCell> row = {
            XCell::str(name), d.entry_accuracy ? num1(*d.entry_accuracy) : XCell::str("N/A"), XCell::str(entry),
            XCell::str(leaving), XCell::str(via), XCell::str(date), XCell::str(duration),
            d.avg_accuracy ? num1(*d.avg_accuracy) : XCell::str("N/A"), XCell::str(ls)};
        for (auto& c : row) c.style = fill;
        row[8].style = (ls == "LIVE") ? XS_GREEN : XS_RED;
        if (still) { row[3].style = XS_STILL; row[6].style = XS_STILL; }
        ws.rows.push_back(row);
    }
    autosize(ws, headers);
    return ws;
}

XSheet build_summary_sheet(const std::vector<CsvRow>& rows, const std::map<RowKey, Details>& details) {
    std::vector<std::string> headers = {"Name", LS_COL, "Total Sessions", "Total Time Present", "Avg Entry Accuracy (%)",
                                        "Currently Present?"};
    XSheet ws = make_sheet("Attendance Summary", headers);
    struct Agg { int sessions = 0; double total = 0; std::vector<double> acc; bool open = false; };
    std::map<PKey, Agg> per;
    for (const auto& r : rows) {
        auto it = details.find(RowKey{r[0], r[1], r[2]});
        Agg& a = per[{r[0], r[4]}];
        a.sessions++;
        if (it != details.end() && it->second.entry_accuracy) a.acc.push_back(*it->second.entry_accuracy);
        if (r[3].empty()) a.open = true;
        else {
            long long s = parse_hms(r[2]), e = parse_hms(r[3]);
            if (s >= 0 && e >= 0) a.total += (double)(e - s);
        }
    }
    for (auto& [key, a] : per) {
        double sum = 0;
        for (double v : a.acc) sum += v;
        ws.rows.push_back({XCell::str(key.first), XCell::str(key.second), XCell::num(std::to_string(a.sessions)),
                           XCell::str(py_timedelta_str((long long)a.total)),
                           a.acc.empty() ? XCell::str("N/A") : num1(sum / a.acc.size()),
                           XCell::str(a.open ? "Yes" : "No")});
    }
    autosize(ws, headers);
    return ws;
}

void build_raw_sheets(const std::string& audit_path, std::vector<XSheet>& sheets) {
    AuditLog audit(audit_path, 0);
    auto rows = audit.read_rows();
    if (rows.empty()) return;
    XSheet ws = make_sheet("Raw Detections", AUDIT_COLUMNS);
    for (const auto& a : rows) {
        int fill = a.confidence >= 80 ? XS_GREEN : a.confidence >= 65 ? XS_AMBER : XS_RED;
        std::vector<XCell> row = {XCell::str(a.name), XCell::num(py_repr(a.confidence)), XCell::str(a.time),
                                  XCell::str(a.date), XCell::str(a.day), XCell::str(a.bbox), XCell::str(a.frame),
                                  XCell::str(a.live_status)};
        for (auto& c : row) c.style = fill;
        ws.rows.push_back(row);
    }
    autosize(ws, AUDIT_COLUMNS);
    sheets.push_back(ws);

    std::vector<std::string> sh = {"Name", LS_COL, "Sightings", "First Seen", "Last Seen", "Avg Confidence (%)"};
    XSheet sum = make_sheet("Raw Detections Summary", sh);
    struct Agg { int count = 0; std::string first, last; std::vector<double> scores; };
    std::map<PKey, Agg> per;
    for (const auto& a : rows) {
        std::string ts = a.date + " " + a.time;
        auto it = per.find({a.name, a.live_status});
        if (it == per.end()) { Agg g; g.first = g.last = ts; it = per.emplace(PKey{a.name, a.live_status}, g).first; }
        Agg& g = it->second;
        g.count++; g.scores.push_back(a.confidence);
        g.first = std::min(g.first, ts); g.last = std::max(g.last, ts);
    }
    for (auto& [key, g] : per) {
        double s = 0;
        for (double v : g.scores) s += v;
        sum.rows.push_back({XCell::str(key.first), XCell::str(key.second), XCell::num(std::to_string(g.count)),
                            XCell::str(g.first), XCell::str(g.last),
                            XCell::num(py_repr(py_round(s / g.scores.size(), 2)))});
    }
    autosize(sum, sh);
    sheets.push_back(sum);
}

}  // namespace

void export_report(const ReportPaths& p) {
    auto rows = read_attendance_rows(p.attendance_csv);
    auto details = read_details(p.details_csv);
    if (rows.empty()) {
        log_line("No attendance sessions on record - no Excel report written.");
        return;
    }
    std::vector<XSheet> sheets;
    sheets.push_back(build_attendance_sheet(rows, details));
    sheets.push_back(build_summary_sheet(rows, details));
    build_raw_sheets(p.audit_csv, sheets);

    if (write_xlsx(p.xlsx, sheets)) {
        log_line("Attendance report rebuilt: " + p.xlsx);
    } else {
        std::string alt = p.xlsx;
        auto pos = alt.rfind(".xlsx");
        if (pos != std::string::npos) alt.replace(pos, 5, "_" + fmt_time(now_tp(), "%H%M%S") + ".xlsx");
        if (write_xlsx(alt, sheets))
            log_line("[WARN] attendance_report.xlsx is open in Excel - saved to " + alt + " instead.");
        else
            log_line("[WARN] Could not write the Excel report.");
    }
}

}  // namespace af
