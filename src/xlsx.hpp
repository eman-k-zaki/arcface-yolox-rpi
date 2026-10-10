// xlsx.hpp - minimal dependency-free .xlsx writer (stored ZIP + SpreadsheetML).
// Supports: several sheets, string/number cells, 7 fixed cell styles, column widths,
// frozen header row and auto-filter - everything attendance_report.xlsx needs.
#pragma once
#include <string>
#include <vector>

namespace af {

enum XlsxStyle { XS_NONE = 0, XS_HEADER = 1, XS_GREEN = 2, XS_AMBER = 3, XS_RED = 4, XS_STILL = 5, XS_GRAY = 6 };

struct XCell {
    bool is_number = false;
    std::string text;        // string value, or numeric text (python-style repr)
    int style = XS_NONE;
    static XCell str(const std::string& s, int style = XS_NONE) { XCell c; c.text = s; c.style = style; return c; }
    static XCell num(const std::string& repr, int style = XS_NONE) { XCell c; c.is_number = true; c.text = repr; c.style = style; return c; }
};

struct XSheet {
    std::string name;
    std::vector<std::vector<XCell>> rows;
    std::vector<double> col_widths;   // 0 = default
    bool freeze_header = true;
    bool autofilter = true;
};

// Returns false if the file cannot be written (e.g. open in Excel on Windows)
bool write_xlsx(const std::string& path, const std::vector<XSheet>& sheets);

}  // namespace af
