// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef DLIB_OOXML_PACKAGE_H_
#define DLIB_OOXML_PACKAGE_H_

#include "ooxml_package_abstract.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <set>
#include <string>
#include <vector>
#include "../zip/zip_archive.h"
#include "xml_scanner.h"

namespace dlib
{

// ----------------------------------------------------------------------------------------

    enum class ooxml_kind
    {
        unknown,
        wordprocessing,
        spreadsheet,
        presentation
    };

    struct ooxml_relationship
    {
        std::string id;
        std::string type;
        std::string target;
        bool external = false;
    };

// ----------------------------------------------------------------------------------------

    class ooxml_package
    {
    public:
        explicit ooxml_package(const std::string& zip_bytes, const zip_limits& limits = zip_limits())
        {
            const zip_archive_reader zip(zip_bytes, limits);
            for (std::size_t i = 0; i < zip.entries().size(); ++i)
            {
                const std::string& stored = zip.entries()[i].name;
                if (!stored.empty() && stored.back() == '/')
                    continue;
                const std::string name = strip_slash(stored);
                // Part names are compared without case; two members naming one part are refused.
                if (parts_.count(key(name)))
                    throw error("ooxml_package: two members name the part " + name);
                parts_[key(name)] = stored_part{ name, zip.read(i) };
                order_.push_back(key(name));
            }
            const auto it = parts_.find(key("[Content_Types].xml"));
            if (it == parts_.end())
                throw error("ooxml_package: [Content_Types].xml is missing");
            it->second.content = xml_to_utf8(it->second.content);
            parse_content_types(it->second.content);
            // XML parts in UTF-16 are converted, so that every reader sees UTF-8.
            for (auto& p : parts_)
            {
                const std::string ct = content_type(p.second.name);
                if (ct.find("xml") != std::string::npos || ends_with(p.first, ".xml") || ends_with(p.first, ".rels"))
                    p.second.content = xml_to_utf8(p.second.content);
            }
        }

        ooxml_kind kind() const
        {
            const std::string main = main_part();
            if (main.empty()) return ooxml_kind::unknown;
            const std::string ct = content_type(main);
            if (ct.find("wordprocessingml") != std::string::npos || ct.find("ms-word") != std::string::npos)
                return ooxml_kind::wordprocessing;
            if (ct.find("spreadsheetml") != std::string::npos || ct.find("ms-excel") != std::string::npos)
                return ooxml_kind::spreadsheet;
            if (ct.find("presentationml") != std::string::npos || ct.find("ms-powerpoint") != std::string::npos)
                return ooxml_kind::presentation;
            return ooxml_kind::unknown;
        }

        std::string main_part() const
        {
            for (const ooxml_relationship& r : relationships(""))
            {
                if (!r.external && ends_with(r.type, "/officeDocument"))
                    return target_part("", r.target);
            }
            return std::string();
        }

        std::vector<std::string> part_names() const
        {
            std::vector<std::string> names;
            for (const std::string& k : order_)
            {
                const auto it = parts_.find(k);
                if (it != parts_.end()) names.push_back(it->second.name);
            }
            return names;
        }

        bool has_part(const std::string& name) const { return parts_.count(key(name)) != 0; }

        const std::string& part(const std::string& name) const
        {
            const auto it = parts_.find(key(name));
            if (it == parts_.end())
                throw error("ooxml_package: no part named " + name);
            return it->second.content;
        }

        void set_part(const std::string& name, const std::string& content)
        {
            const std::string k = key(name);
            const auto it = parts_.find(k);
            if (it != parts_.end())
            {
                it->second.content = content;
                return;
            }
            parts_[k] = stored_part{ name, content };
            if (std::find(order_.begin(), order_.end(), k) == order_.end())
                order_.push_back(k);
        }

        void remove_part(const std::string& name)
        {
            const std::string k = key(name);
            parts_.erase(k);
            overrides_.erase("/" + k);
            order_.erase(std::remove(order_.begin(), order_.end(), k), order_.end());
        }

        std::string content_type(const std::string& name) const
        {
            const auto o = overrides_.find("/" + key(name));
            if (o != overrides_.end()) return o->second;
            const std::size_t dot = name.rfind('.');
            if (dot != std::string::npos && name.find('/', dot) == std::string::npos)
            {
                const auto d = defaults_.find(key(name.substr(dot + 1)));
                if (d != defaults_.end()) return d->second;
            }
            return std::string();
        }

        void set_override(const std::string& name, const std::string& type)
        {
            overrides_["/" + key(name)] = type;
        }

        static std::string rels_name(const std::string& source)
        {
            if (source.empty()) return "_rels/.rels";
            const std::size_t slash = source.rfind('/');
            if (slash == std::string::npos) return "_rels/" + source + ".rels";
            return source.substr(0, slash) + "/_rels/" + source.substr(slash + 1) + ".rels";
        }

        std::vector<ooxml_relationship> relationships(const std::string& source) const
        {
            std::vector<ooxml_relationship> rels;
            const auto it = parts_.find(key(rels_name(source)));
            if (it == parts_.end()) return rels;
            const std::string& xml = it->second.content;
            for (const xml_token& t : xml_tokenize(xml))
            {
                if ((t.kind != xml_token::start_tag && t.kind != xml_token::empty_tag) ||
                    xml_local_name(t.name) != "Relationship")
                    continue;
                ooxml_relationship r;
                for (const xml_attribute& a : t.attributes)
                {
                    const std::string v = xml_unescape(xml.substr(a.value_begin, a.value_end - a.value_begin));
                    if (a.name == "Id") r.id = v;
                    else if (a.name == "Type") r.type = v;
                    else if (a.name == "Target") r.target = v;
                    else if (a.name == "TargetMode") r.external = (v == "External");
                }
                rels.push_back(r);
            }
            return rels;
        }

        static std::string resolve_target(const std::string& source, const std::string& target)
        {
            const std::string out = fold_path(source, target);
            // Percent-encoded names ("my%20image.png") map to the stored member name.
            std::string decoded;
            for (std::size_t i = 0; i < out.size(); ++i)
            {
                if (out[i] == '%' && i + 2 < out.size() && std::isxdigit(static_cast<unsigned char>(out[i + 1])) &&
                    std::isxdigit(static_cast<unsigned char>(out[i + 2])))
                {
                    decoded.push_back(static_cast<char>(std::stoi(out.substr(i + 1, 2), nullptr, 16)));
                    i += 2;
                }
                else
                {
                    decoded.push_back(out[i]);
                }
            }
            return decoded;
        }

        std::string target_part(const std::string& source, const std::string& target) const
        {
            const std::string decoded = resolve_target(source, target);
            auto it = parts_.find(key(decoded));
            if (it != parts_.end()) return it->second.name;
            it = parts_.find(key(fold_path(source, target)));
            if (it != parts_.end()) return it->second.name;
            return decoded;
        }

        std::vector<std::string> collect_garbage()
        {
            std::set<std::string> reachable;
            std::vector<std::string> todo(1, std::string());
            while (!todo.empty())
            {
                const std::string src = todo.back();
                todo.pop_back();
                if (!src.empty())
                {
                    if (reachable.count(key(src))) continue;
                    reachable.insert(key(src));
                }
                for (const ooxml_relationship& r : relationships(src))
                {
                    if (r.external) continue;
                    const std::string target = target_part(src, r.target);
                    if (has_part(target) && !reachable.count(key(target)))
                        todo.push_back(target);
                }
            }
            std::vector<std::string> removed;
            for (const std::string& name : part_names())
            {
                const std::string k = key(name);
                if (k == "[content_types].xml" || k == "_rels/.rels") continue;
                if (reachable.count(k)) continue;
                if (is_rels(name) && reachable.count(key(rels_source(name)))) continue;
                removed.push_back(name);
            }
            for (const std::string& name : removed)
                remove_part(name);
            // Overrides for parts that no longer exist.
            for (auto it = overrides_.begin(); it != overrides_.end();)
            {
                if (!parts_.count(it->first.substr(1))) it = overrides_.erase(it);
                else ++it;
            }
            return removed;
        }

        std::string save(int level = 6) const
        {
            zip_archive_writer w(level);
            w.add("[Content_Types].xml", build_content_types());
            for (const std::string& name : part_names())
            {
                if (key(name) == "[content_types].xml") continue;
                w.add(name, part(name));
            }
            return w.finish();
        }

        static bool is_rels(const std::string& name)
        {
            const std::string k = key(name);
            return ends_with(k, ".rels") && (k.compare(0, 6, "_rels/") == 0 || k.find("/_rels/") != std::string::npos);
        }

        static std::string rels_source(const std::string& rels)
        {
            const std::string k = key(rels);
            if (k == "_rels/.rels") return std::string();
            const std::size_t pos = k.rfind("_rels/");
            if (pos == std::string::npos || rels.size() < pos + 6 + 5) return std::string();
            const std::string folder = rels.substr(0, pos);
            const std::string file = rels.substr(pos + 6, rels.size() - pos - 6 - 5);
            return folder + file;
        }

        static bool ends_with(const std::string& s, const std::string& suffix)
        {
            return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
        }

    private:
        struct stored_part
        {
            std::string name;       // as stored, without the leading slash
            std::string content;
        };

        // Lookup key of a part name: ASCII letters in lower case, as OPC compares them.
        static std::string key(const std::string& name)
        {
            std::string k = name;
            for (char& c : k) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + 32);
            return k;
        }

        static std::string strip_slash(const std::string& name)
        {
            return (!name.empty() && name[0] == '/') ? name.substr(1) : name;
        }

        // The target resolved against the folder of source, with "." and ".." folded.
        static std::string fold_path(const std::string& source, const std::string& target)
        {
            std::string path;
            if (!target.empty() && target[0] == '/')
            {
                path = target.substr(1);
            }
            else
            {
                const std::size_t slash = source.rfind('/');
                path = (slash == std::string::npos ? std::string() : source.substr(0, slash + 1)) + target;
            }
            std::vector<std::string> segs;
            std::size_t start = 0;
            while (start <= path.size())
            {
                std::size_t slash = path.find('/', start);
                if (slash == std::string::npos) slash = path.size();
                const std::string seg = path.substr(start, slash - start);
                if (seg == "..") { if (!segs.empty()) segs.pop_back(); }
                else if (!seg.empty() && seg != ".") segs.push_back(seg);
                start = slash + 1;
            }
            std::string out;
            for (const std::string& seg : segs)
            {
                if (!out.empty()) out += "/";
                out += seg;
            }
            return out;
        }

        void parse_content_types(const std::string& xml)
        {
            for (const xml_token& t : xml_tokenize(xml))
            {
                if (t.kind != xml_token::start_tag && t.kind != xml_token::empty_tag) continue;
                const std::string local = xml_local_name(t.name);
                std::string ext, part_name, type;
                for (const xml_attribute& a : t.attributes)
                {
                    const std::string v = xml_unescape(xml.substr(a.value_begin, a.value_end - a.value_begin));
                    if (a.name == "Extension") ext = v;
                    else if (a.name == "PartName") part_name = v;
                    else if (a.name == "ContentType") type = v;
                }
                if (local == "Default" && !ext.empty())
                {
                    defaults_[key(ext)] = type;
                    default_order_.push_back(key(ext));
                }
                else if (local == "Override" && !part_name.empty())
                {
                    overrides_["/" + key(strip_slash(part_name))] = type;
                }
            }
        }

        std::string build_content_types() const
        {
            std::string x = "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\"?>\r\n"
                            "<Types xmlns=\"http://schemas.openxmlformats.org/package/2006/content-types\">";
            std::set<std::string> done;
            for (const std::string& ext : default_order_)
            {
                if (done.count(ext)) continue;
                done.insert(ext);
                x += "<Default Extension=\"" + xml_escape_attribute(ext) + "\" ContentType=\"" +
                     xml_escape_attribute(defaults_.at(ext)) + "\"/>";
            }
            for (const auto& o : overrides_)
            {
                const auto it = parts_.find(o.first.substr(1));
                if (it == parts_.end()) continue;
                x += "<Override PartName=\"" + xml_escape_attribute("/" + it->second.name) + "\" ContentType=\"" +
                     xml_escape_attribute(o.second) + "\"/>";
            }
            x += "</Types>";
            return x;
        }

        std::map<std::string, stored_part> parts_;      // by key()
        std::vector<std::string> order_;                // keys, in archive order
        std::map<std::string, std::string> defaults_;   // by lower case extension
        std::vector<std::string> default_order_;
        std::map<std::string, std::string> overrides_;  // by "/" + key()
    };

// ----------------------------------------------------------------------------------------

    namespace ooxml_text_impl
    {
        inline bool ends_with(const std::string& s, const char* suffix)
        {
            const std::size_t n = std::char_traits<char>::length(suffix);
            return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
        }

        inline std::string raw_value(const std::string& xml, const xml_attribute& a)
        {
            return xml_unescape(xml.substr(a.value_begin, a.value_end - a.value_begin));
        }

        // The value of the namespaced attribute whose local name is local ("r:id" for "id").
        inline std::string prefixed_attribute(const std::string& xml, const xml_token& t, const char* local)
        {
            for (const auto& a : t.attributes)
                if (!xml_prefix(a.name).empty() && xml_local_name(a.name) == local)
                    return raw_value(xml, a);
            return "";
        }

        inline std::string plain_attribute(const std::string& xml, const xml_token& t, const char* name)
        {
            for (const auto& a : t.attributes)
                if (a.name == name) return raw_value(xml, a);
            return "";
        }

        inline std::string character_data(const std::string& xml, const xml_token& t)
        {
            const std::string raw = xml.substr(t.content_begin, t.content_end - t.content_begin);
            return t.kind == xml_token::cdata ? raw : xml_unescape(raw);
        }

        inline void push_trimmed(std::vector<std::string>& out, const std::string& s)
        {
            const char* blanks = " \t\r\n";
            const std::size_t b = s.find_first_not_of(blanks);
            if (b == std::string::npos) return;
            out.push_back(s.substr(b, s.find_last_not_of(blanks) - b + 1));
        }

        // The internal parts that source designates through relationships whose type ends with
        // type_suffix, in the order of the relationships.
        inline std::vector<std::string> related_parts(const ooxml_package& pkg, const std::string& source,
            const char* type_suffix)
        {
            std::vector<std::string> out;
            for (const auto& r : pkg.relationships(source))
            {
                if (r.external || !ends_with(r.type, type_suffix)) continue;
                const std::string name = pkg.target_part(source, r.target);
                if (pkg.has_part(name)) out.push_back(name);
            }
            return out;
        }

        // The parts listed by the elements named list_item of source (sldId, sheet) through their
        // relationship identifier, in document order, keeping the relationships of type_suffix.
        inline std::vector<std::string> listed_parts(const ooxml_package& pkg, const std::string& source,
            const char* list_item, const char* type_suffix)
        {
            std::map<std::string, std::string> by_id;
            for (const auto& r : pkg.relationships(source))
                if (!r.external && ends_with(r.type, type_suffix))
                    by_id[r.id] = pkg.target_part(source, r.target);
            std::vector<std::string> out;
            std::set<std::string> seen;
            const std::string& xml = pkg.part(source);
            for (const auto& t : xml_tokenize(xml))
            {
                if ((t.kind != xml_token::start_tag && t.kind != xml_token::empty_tag) ||
                    xml_local_name(t.name) != list_item)
                    continue;
                const auto it = by_id.find(prefixed_attribute(xml, t, "id"));
                if (it != by_id.end() && pkg.has_part(it->second) && seen.insert(it->second).second)
                    out.push_back(it->second);
            }
            return out;
        }

        /*
            Paragraphs of a WordprocessingML (word) or DrawingML part: a p element holds the text
            of the t elements it contains, nested paragraphs (text boxes) coming out on their own.
            Properties, deleted and moved-away text, field instructions, the fallback copies of
            alternate content and, in DrawingML, fields (slide numbers, dates) are skipped whole.
        */
        inline void read_paragraphs(const std::string& xml, bool word, std::vector<std::string>& out)
        {
            static const std::set<std::string> word_skipped = {
                "pPr", "rPr", "sectPr", "tblPr", "trPr", "tcPr", "tblGrid", "del", "moveFrom", "delText",
                "instrText", "delInstrText", "Fallback"};
            static const std::set<std::string> drawing_skipped = {
                "pPr", "rPr", "endParaRPr", "bodyPr", "lstStyle", "fld", "Fallback"};
            const std::set<std::string>& skipped = word ? word_skipped : drawing_skipped;
            std::vector<std::string> open;
            std::size_t skip_depth = 0;
            int in_text = 0;
            for (const auto& t : xml_tokenize(xml))
            {
                if (t.kind == xml_token::start_tag)
                {
                    const std::string local = xml_local_name(t.name);
                    if (skip_depth || skipped.count(local)) { ++skip_depth; continue; }
                    if (local == "p") open.emplace_back();
                    else if (local == "t") ++in_text;
                }
                else if (t.kind == xml_token::end_tag)
                {
                    if (skip_depth) { --skip_depth; continue; }
                    const std::string local = xml_local_name(t.name);
                    if (local == "p" && !open.empty())
                    {
                        push_trimmed(out, open.back());
                        open.pop_back();
                    }
                    else if (local == "t" && in_text > 0) --in_text;
                }
                else if (t.kind == xml_token::empty_tag)
                {
                    if (skip_depth || open.empty()) continue;
                    const std::string local = xml_local_name(t.name);
                    if (local == "br" || local == "cr") open.back() += '\n';
                    else if (word && local == "tab") open.back() += '\t';
                    else if (word && local == "noBreakHyphen") open.back() += '-';
                }
                else if ((t.kind == xml_token::text || t.kind == xml_token::cdata) && in_text && !skip_depth &&
                         !open.empty())
                {
                    open.back() += character_data(xml, t);
                }
            }
            for (const auto& p : open) push_trimmed(out, p);
        }

        // The shared strings of a workbook: each si item is the text of its t elements, phonetic
        // runs (rPh) excepted.
        inline std::vector<std::string> shared_strings(const std::string& xml)
        {
            std::vector<std::string> items;
            std::size_t skip_depth = 0;
            bool in_item = false;
            int in_text = 0;
            for (const auto& t : xml_tokenize(xml))
            {
                const bool tag = t.kind == xml_token::start_tag || t.kind == xml_token::end_tag ||
                                 t.kind == xml_token::empty_tag;
                const std::string local = tag ? xml_local_name(t.name) : std::string();
                if (t.kind == xml_token::start_tag)
                {
                    if (skip_depth || local == "rPh") { ++skip_depth; continue; }
                    if (local == "si") { items.emplace_back(); in_item = true; }
                    else if (local == "t") ++in_text;
                }
                else if (t.kind == xml_token::end_tag)
                {
                    if (skip_depth) { --skip_depth; continue; }
                    if (local == "si") in_item = false;
                    else if (local == "t" && in_text > 0) --in_text;
                }
                else if (t.kind == xml_token::empty_tag)
                {
                    if (local == "si" && !skip_depth) items.emplace_back();
                }
                else if ((t.kind == xml_token::text || t.kind == xml_token::cdata) && in_item && in_text &&
                         !skip_depth)
                {
                    items.back() += character_data(xml, t);
                }
            }
            return items;
        }

        // The rows of a worksheet, each the text cells of the row joined by tabs: shared strings,
        // inline strings and the text results of formulas. Numbers, booleans and errors are left out.
        inline void read_sheet(const std::string& xml, const std::vector<std::string>& shared,
            std::vector<std::string>& out)
        {
            std::vector<std::string> cells;
            std::string type, value, inline_text;
            bool in_cell = false, in_value = false, in_inline = false;
            int in_text = 0;
            std::size_t skip_depth = 0;
            for (const auto& t : xml_tokenize(xml))
            {
                const bool tag = t.kind == xml_token::start_tag || t.kind == xml_token::end_tag ||
                                 t.kind == xml_token::empty_tag;
                const std::string local = tag ? xml_local_name(t.name) : std::string();
                if (t.kind == xml_token::start_tag)
                {
                    if (skip_depth || local == "rPh") { ++skip_depth; continue; }
                    if (local == "row") cells.clear();
                    else if (local == "c")
                    {
                        in_cell = true;
                        type = plain_attribute(xml, t, "t");
                        value.clear();
                        inline_text.clear();
                    }
                    else if (local == "v" && in_cell) in_value = true;
                    else if (local == "is" && in_cell) in_inline = true;
                    else if (local == "t" && in_inline) ++in_text;
                }
                else if (t.kind == xml_token::end_tag)
                {
                    if (skip_depth) { --skip_depth; continue; }
                    if (local == "v") in_value = false;
                    else if (local == "is") in_inline = false;
                    else if (local == "t" && in_text > 0) --in_text;
                    else if (local == "c" && in_cell)
                    {
                        in_cell = false;
                        std::string text;
                        if (type == "s")
                        {
                            std::size_t index = 0;
                            bool digits = !value.empty() && value.size() < 10;
                            for (char ch : value)
                            {
                                if (ch < '0' || ch > '9') { digits = false; break; }
                                index = index * 10 + static_cast<std::size_t>(ch - '0');
                            }
                            if (digits && index < shared.size()) text = shared[index];
                        }
                        else if (type == "inlineStr") text = inline_text;
                        else if (type == "str") text = value;
                        std::vector<std::string> trimmed;
                        push_trimmed(trimmed, text);
                        if (!trimmed.empty()) cells.push_back(trimmed[0]);
                    }
                    else if (local == "row")
                    {
                        std::string row;
                        for (std::size_t i = 0; i < cells.size(); ++i)
                        {
                            if (i) row += '\t';
                            row += cells[i];
                        }
                        push_trimmed(out, row);
                        cells.clear();
                    }
                }
                else if (t.kind == xml_token::text || t.kind == xml_token::cdata)
                {
                    if (skip_depth) continue;
                    if (in_value) value += character_data(xml, t);
                    else if (in_inline && in_text) inline_text += character_data(xml, t);
                }
            }
        }
    }

    inline std::vector<std::string> read_ooxml_text(
        const ooxml_package& pkg
    )
    {
        using namespace ooxml_text_impl;
        std::vector<std::string> out;
        const std::string main = pkg.main_part();
        if (main.empty() || !pkg.has_part(main)) return out;
        switch (pkg.kind())
        {
            case ooxml_kind::wordprocessing:
            {
                read_paragraphs(pkg.part(main), true, out);
                for (const char* type : {"/footnotes", "/endnotes"})
                    for (const auto& part : related_parts(pkg, main, type))
                        read_paragraphs(pkg.part(part), true, out);
                break;
            }
            case ooxml_kind::presentation:
            {
                std::vector<std::string> slides = listed_parts(pkg, main, "sldId", "/slide");
                if (slides.empty()) slides = related_parts(pkg, main, "/slide");
                for (const auto& slide : slides)
                {
                    read_paragraphs(pkg.part(slide), false, out);
                    for (const auto& notes : related_parts(pkg, slide, "/notesSlide"))
                        read_paragraphs(pkg.part(notes), false, out);
                }
                break;
            }
            case ooxml_kind::spreadsheet:
            {
                std::vector<std::string> shared;
                for (const auto& part : related_parts(pkg, main, "/sharedStrings"))
                    shared = shared_strings(pkg.part(part));
                std::vector<std::string> sheets = listed_parts(pkg, main, "sheet", "/worksheet");
                if (sheets.empty()) sheets = related_parts(pkg, main, "/worksheet");
                for (const auto& sheet : sheets)
                    read_sheet(pkg.part(sheet), shared, out);
                break;
            }
            default:
                break;
        }
        return out;
    }

// ----------------------------------------------------------------------------------------

}

#endif // DLIB_OOXML_PACKAGE_H_
