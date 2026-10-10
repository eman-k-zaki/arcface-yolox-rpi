// report.hpp - builds attendance_report.xlsx from the CSV files (port of export_report())
#pragma once
#include <string>

namespace af {

struct ReportPaths {
    std::string attendance_csv, details_csv, audit_csv, xlsx;
};
void export_report(const ReportPaths& paths);

}  // namespace af
