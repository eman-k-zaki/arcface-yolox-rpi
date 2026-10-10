#include "xlsx.hpp"

#include <algorithm>
#include <cstdint>
#include <fstream>
#include <sstream>

namespace af {
namespace {

uint32_t crc32_bytes(const std::string& s) {
    static uint32_t table[256];
    static bool init = false;
    if (!init) {
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1;
            table[i] = c;
        }
        init = true;
    }
    uint32_t c = 0xFFFFFFFFu;
    for (unsigned char ch : s) c = table[(c ^ ch) & 0xFF] ^ (c >> 8);
    return c ^ 0xFFFFFFFFu;
}

struct ZipEntry { std::string name, data; uint32_t crc, offset; };

void le16(std::string& o, uint32_t v) { o.push_back((char)(v & 0xFF)); o.push_back((char)((v >> 8) & 0xFF)); }
void le32(std::string& o, uint32_t v) { le16(o, v & 0xFFFF); le16(o, v >> 16); }

std::string make_zip(std::vector<ZipEntry>& files) {
    const uint32_t dos_time = 0, dos_date = ((2024 - 1980) << 9) | (1 << 5) | 1;
    std::string out;
    for (auto& f : files) {
        f.crc = crc32_bytes(f.data);
        f.offset = (uint32_t)out.size();
        le32(out, 0x04034b50); le16(out, 20); le16(out, 0x0800); le16(out, 0);  // stored, UTF-8 names
        le16(out, dos_time); le16(out, dos_date);
        le32(out, f.crc); le32(out, (uint32_t)f.data.size()); le32(out, (uint32_t)f.data.size());
        le16(out, (uint32_t)f.name.size()); le16(out, 0);
        out += f.name; out += f.data;
    }
    uint32_t cd_start = (uint32_t)out.size();
    for (auto& f : files) {
        le32(out, 0x02014b50); le16(out, 20); le16(out, 20); le16(out, 0x0800); le16(out, 0);
        le16(out, dos_time); le16(out, dos_date);
        le32(out, f.crc); le32(out, (uint32_t)f.data.size()); le32(out, (uint32_t)f.data.size());
        le16(out, (uint32_t)f.name.size()); le16(out, 0); le16(out, 0); le16(out, 0); le16(out, 0);
        le32(out, 0); le32(out, f.offset);
        out += f.name;
    }
    uint32_t cd_size = (uint32_t)out.size() - cd_start;
    le32(out, 0x06054b50); le16(out, 0); le16(out, 0);
    le16(out, (uint32_t)files.size()); le16(out, (uint32_t)files.size());
    le32(out, cd_size); le32(out, cd_start); le16(out, 0);
    return out;
}

std::string xml_escape(const std::string& s) {
    std::string o;
    for (unsigned char c : s) {
        switch (c) {
            case '&': o += "&amp;"; break;
            case '<': o += "&lt;"; break;
            case '>': o += "&gt;"; break;
            case '"': o += "&quot;"; break;
            default:
                if (c < 0x20 && c != '\t' && c != '\n' && c != '\r') break;  // illegal in XML 1.0
                o += (char)c;
        }
    }
    return o;
}

std::string col_letters(int idx /*1-based*/) {
    std::string s;
    while (idx > 0) { int r = (idx - 1) % 26; s.insert(s.begin(), (char)('A' + r)); idx = (idx - 1) / 26; }
    return s;
}

const char* kStyles = R"(<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
<fonts count="2"><font><sz val="11"/><name val="Calibri"/><family val="2"/></font>
<font><b/><sz val="11"/><color rgb="FFFFFFFF"/><name val="Calibri"/><family val="2"/></font></fonts>
<fills count="8"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FF2F5496"/><bgColor rgb="FF2F5496"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFC6EFCE"/><bgColor rgb="FFC6EFCE"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFFFEB9C"/><bgColor rgb="FFFFEB9C"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFFFC7CE"/><bgColor rgb="FFFFC7CE"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFBDD7EE"/><bgColor rgb="FFBDD7EE"/></patternFill></fill>
<fill><patternFill patternType="solid"><fgColor rgb="FFE7E6E6"/><bgColor rgb="FFE7E6E6"/></patternFill></fill></fills>
<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
<cellXfs count="7">
<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>
<xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1"><alignment horizontal="center"/></xf>
<xf numFmtId="0" fontId="0" fillId="3" borderId="0" xfId="0" applyFill="1"/>
<xf numFmtId="0" fontId="0" fillId="4" borderId="0" xfId="0" applyFill="1"/>
<xf numFmtId="0" fontId="0" fillId="5" borderId="0" xfId="0" applyFill="1"/>
<xf numFmtId="0" fontId="0" fillId="6" borderId="0" xfId="0" applyFill="1"/>
<xf numFmtId="0" fontId="0" fillId="7" borderId="0" xfId="0" applyFill="1"/>
</cellXfs>
<cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>)";

std::string sheet_xml(const XSheet& sh, bool first) {
    size_t ncols = 0;
    for (auto& r : sh.rows) ncols = std::max(ncols, r.size());
    std::ostringstream o;
    o << R"(<?xml version="1.0" encoding="UTF-8" standalone="yes"?>)"
      << R"(<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">)";
    if (!sh.rows.empty() && ncols)
        o << "<dimension ref=\"A1:" << col_letters((int)ncols) << sh.rows.size() << "\"/>";
    o << "<sheetViews><sheetView workbookViewId=\"0\"" << (first ? " tabSelected=\"1\"" : "") << ">";
    if (sh.freeze_header)
        o << R"(<pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/><selection pane="bottomLeft"/>)";
    o << "</sheetView></sheetViews><sheetFormatPr defaultRowHeight=\"15\"/>";
    bool any_w = false;
    for (double w : sh.col_widths) if (w > 0) any_w = true;
    if (any_w) {
        o << "<cols>";
        for (size_t i = 0; i < sh.col_widths.size(); ++i)
            if (sh.col_widths[i] > 0)
                o << "<col min=\"" << i + 1 << "\" max=\"" << i + 1 << "\" width=\"" << sh.col_widths[i]
                  << "\" customWidth=\"1\"/>";
        o << "</cols>";
    }
    o << "<sheetData>";
    for (size_t r = 0; r < sh.rows.size(); ++r) {
        o << "<row r=\"" << r + 1 << "\">";
        for (size_t c = 0; c < sh.rows[r].size(); ++c) {
            const XCell& cell = sh.rows[r][c];
            std::string ref = col_letters((int)c + 1) + std::to_string(r + 1);
            o << "<c r=\"" << ref << "\"";
            if (cell.style) o << " s=\"" << cell.style << "\"";
            if (cell.is_number) o << "><v>" << cell.text << "</v></c>";
            else o << " t=\"inlineStr\"><is><t xml:space=\"preserve\">" << xml_escape(cell.text) << "</t></is></c>";
        }
        o << "</row>";
    }
    o << "</sheetData>";
    if (sh.autofilter && !sh.rows.empty() && ncols)
        o << "<autoFilter ref=\"A1:" << col_letters((int)ncols) << sh.rows.size() << "\"/>";
    o << "</worksheet>";
    return o.str();
}

}  // namespace

bool write_xlsx(const std::string& path, const std::vector<XSheet>& sheets) {
    std::vector<ZipEntry> files;
    std::ostringstream ct, wb, rels;
    ct << R"(<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/><Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>)";
    wb << R"(<?xml version="1.0" encoding="UTF-8" standalone="yes"?><workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>)";
    rels << R"(<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">)";
    for (size_t i = 0; i < sheets.size(); ++i) {
        size_t n = i + 1;
        ct << "<Override PartName=\"/xl/worksheets/sheet" << n
           << ".xml\" ContentType=\"application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml\"/>";
        wb << "<sheet name=\"" << xml_escape(sheets[i].name) << "\" sheetId=\"" << n << "\" r:id=\"rId" << n << "\"/>";
        rels << "<Relationship Id=\"rId" << n
             << "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet\" Target=\"worksheets/sheet"
             << n << ".xml\"/>";
        files.push_back({"xl/worksheets/sheet" + std::to_string(n) + ".xml", sheet_xml(sheets[i], i == 0), 0, 0});
    }
    ct << "</Types>";
    wb << "</sheets></workbook>";
    rels << "<Relationship Id=\"rId" << sheets.size() + 1
         << "\" Type=\"http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles\" Target=\"styles.xml\"/></Relationships>";
    std::vector<ZipEntry> ordered;
    ordered.push_back({"[Content_Types].xml", ct.str(), 0, 0});
    ordered.push_back({"_rels/.rels",
        R"(<?xml version="1.0" encoding="UTF-8" standalone="yes"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>)",
        0, 0});
    ordered.push_back({"xl/workbook.xml", wb.str(), 0, 0});
    ordered.push_back({"xl/_rels/workbook.xml.rels", rels.str(), 0, 0});
    ordered.push_back({"xl/styles.xml", kStyles, 0, 0});
    for (auto& f : files) ordered.push_back(std::move(f));
    std::string zip = make_zip(ordered);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(zip.data(), (std::streamsize)zip.size());
    f.flush();
    return (bool)f;
}

}  // namespace af
