// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#include "corpus.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <set>
#include <sstream>
#include <dlib/data_io/language_model_data.h>
#include <dlib/documents/ooxml_package.h>
#include <dlib/documents/pdf_text.h>
#include <dlib/documents/xml_scanner.h>
#include <dlib/privacy/document_anonymizer.h>
#include <dlib/privacy/secret_formats.h>
#include "keys.h"
#include "schema.h"

namespace albireo
{
namespace training
{
    namespace
    {
        std::string joined(const std::vector<std::string>& lines)
        {
            std::string out;
            for (const auto& l : lines)
            {
                if (l.empty()) continue;
                if (!out.empty()) out += '\n';
                out += l;
            }
            return out;
        }

        // The last code point of s and the byte where it starts.
        char32_t last_code_point(const std::string& s, size_t& start)
        {
            start = s.size();
            while (start > 0)
            {
                --start;
                if ((static_cast<unsigned char>(s[start]) & 0xC0) != 0x80) break;
            }
            size_t i = start;
            return start < s.size() ? dlib::privacy_impl::utf8_next(s, i) : 0;
        }

        // Joins the lines of a page, the word cut by a hyphen at the end of a line included.
        std::string page_text(const std::vector<dlib::pdf_text_segment>& segments)
        {
            std::vector<std::string> lines;
            size_t line = static_cast<size_t>(-1);
            for (const auto& s : segments)
            {
                if (lines.empty() || s.line != line)
                {
                    lines.push_back(s.text);
                    line = s.line;
                }
                else
                {
                    lines.back() += '\t';
                    lines.back() += s.text;
                }
            }
            std::string out;
            for (const auto& l : lines)
            {
                if (l.empty()) continue;
                if (out.empty()) { out = l; continue; }
                size_t hyphen = 0;
                const char32_t last = last_code_point(out, hyphen);
                size_t first_end = 0;
                const char32_t first = dlib::privacy_impl::utf8_next(l, first_end);
                bool cut = false;
                if ((last == '-' || last == 0xAD) && hyphen > 0 && dlib::privacy_impl::is_lower(first))
                {
                    size_t before = 0;
                    const char32_t letter = last_code_point(out.substr(0, hyphen), before);
                    cut = dlib::privacy_impl::is_letter(letter);
                }
                if (cut)
                {
                    out.erase(hyphen);
                    out += l;
                }
                else
                {
                    out += '\n';
                    out += l;
                }
            }
            return out;
        }

        bool family_reads(const std::string& family, dlib::document_format f)
        {
            switch (f)
            {
                case dlib::document_format::docx: return family == "word";
                case dlib::document_format::pptx: return family == "powerpoint";
                case dlib::document_format::xlsx: return family == "excel";
                case dlib::document_format::pdf: return family == "pdf";
                case dlib::document_format::text:
                case dlib::document_format::delimited:
                case dlib::document_format::markup:
                    return family == "text" || family == "markdown" || family == "html" || family == "data" ||
                           family == "code";
                default: return false;
            }
        }

        std::string lower_words(const std::string& text)
        {
            std::string out, word;
            size_t i = 0;
            auto end_word = [&]() {
                if (word.empty()) return;
                if (!out.empty()) out += ' ';
                out += word;
                word.clear();
            };
            while (i < text.size())
            {
                const char32_t c = dlib::privacy_impl::utf8_next(text, i);
                if (dlib::privacy_impl::is_letter(c) || dlib::privacy_impl::is_ascii_digit(c))
                    dlib::privacy_impl::utf8_append(word, dlib::privacy_impl::to_lower(c));
                else
                    end_word();
            }
            end_word();
            return out;
        }

        // The signature of a text as an entry keeps it (0.15.0): its 64 values of 16 bits in hexadecimal.
        std::string signature_text(const std::vector<uint16_t>& values)
        {
            static const char* const digits = "0123456789abcdef";
            std::string out;
            out.reserve(4 * values.size());
            for (const uint16_t v : values)
                for (int shift = 12; shift >= 0; shift -= 4)
                    out += digits[(v >> shift) & 15];
            return out;
        }

        bool signature_values(const std::string& text, std::vector<uint16_t>& values)
        {
            if (text.size() != 4 * dlib::minhash_size)
                return false;
            values.assign(dlib::minhash_size, 0);
            for (size_t i = 0; i < text.size(); ++i)
            {
                const char c = text[i];
                const int d = c >= '0' && c <= '9' ? c - '0' : c >= 'a' && c <= 'f' ? c - 'a' + 10 : -1;
                if (d < 0)
                    return false;
                values[i / 4] = static_cast<uint16_t>((values[i / 4] << 4) | d);
            }
            return true;
        }

        const char* const corpus_magic = "ATC1";
        const char* const walk_magic = "ATW1";

        // A file of a listing (0.15.0): its path, size, time of writing, attributes, reason, root and walk.
        json listing_json(const file_facts& f, const std::string& reason)
        {
            json a = json::array();
            a.push_back(f.path);
            a.push_back(static_cast<unsigned long long>(f.size));
            a.push_back(static_cast<long long>(f.modified));
            a.push_back(static_cast<long long>((f.hidden ? 1 : 0) | (f.system ? 2 : 0) | (f.encrypted ? 4 : 0) |
                (f.on_demand ? 8 : 0) | (f.link ? 16 : 0)));
            a.push_back(reason);
            a.push_back(static_cast<unsigned long long>(f.root));
            a.push_back(static_cast<unsigned long long>(f.walk));
            return a;
        }

        bool listing_of(const json& a, file_facts& f, std::string& reason)
        {
            if (!a.is_array() || a.size() != 7 || !a[0].is_string() || !a[1].is_number() || !a[2].is_number() ||
                    !a[3].is_number() || !a[4].is_string() || !a[5].is_number() || !a[6].is_number() ||
                    a[1].as_double() < 0 || a[5].as_double() < 0 || a[5].as_double() > 255 || a[6].as_double() < 0 ||
                    a[6].as_double() > 15)
                return false;
            f.path = a[0].as_string();
            f.size = static_cast<uint64_t>(a[1].as_int());
            f.modified = a[2].as_int();
            const long long flags = a[3].as_int();
            f.hidden = (flags & 1) != 0;
            f.system = (flags & 2) != 0;
            f.encrypted = (flags & 4) != 0;
            f.on_demand = (flags & 8) != 0;
            f.link = (flags & 16) != 0;
            reason = a[4].as_string();
            f.root = static_cast<size_t>(a[5].as_int());
            f.walk = static_cast<unsigned>(a[6].as_int());
            return !f.path.empty() && reason.size() <= 32;
        }
        const char* const entry_magic = "ATD1";

        std::string corpus_key(const std::string& data_key)
        {
            return hkdf_sha256(data_key, std::string(), "albireo-training corpus", 32);
        }

        const char* const dialogue_magic = "ATG1";

        std::string dialogue_key(const std::string& data_key)
        {
            return hkdf_sha256(data_key, std::string(), "albireo-training dialogues", 32);
        }
    }

    extraction extract_text(const std::string& bytes, const std::string& family)
    {
        extraction x;
        try
        {
            const dlib::document_format f = dlib::detect_document_format(bytes);
            x.format = dlib::document_format_name(f);
            if (f == dlib::document_format::legacy_office)
            {
                x.reason = "protected";
                return x;
            }
            if (!family_reads(family, f))
            {
                x.reason = "format";
                return x;
            }
            switch (f)
            {
                case dlib::document_format::docx:
                case dlib::document_format::pptx:
                case dlib::document_format::xlsx:
                {
                    // A package of a few MiB never needs more than a few hundred MiB of parts: a
                    // part or a whole beyond the bound is refused before it is inflated.
                    dlib::zip_limits limits;
                    limits.max_total_size = std::min<std::uint64_t>(256ull << 20,
                        std::max<std::uint64_t>(32ull << 20, static_cast<std::uint64_t>(bytes.size()) * 64));
                    limits.max_entry_size = limits.max_total_size;
                    limits.max_entries = 5000;
                    const dlib::ooxml_package package(bytes, limits);
                    x.text = joined(dlib::read_ooxml_text(package));
                    break;
                }
                case dlib::document_format::pdf:
                {
                    const dlib::pdf_text_document doc = dlib::read_pdf_text(bytes);
                    std::vector<std::string> pages;
                    for (const auto& page : dlib::layout_pdf_text(doc)) pages.push_back(page_text(page));
                    x.text = joined(pages);
                    break;
                }
                default:
                {
                    dlib::privacy_impl::text_encoding encoding;
                    std::string decoded = dlib::privacy_impl::decode_text(bytes, encoding);
                    if (family == "html")
                    {
                        x.format = "html";
                        x.text = joined(dlib::read_html_text(decoded));
                    }
                    else
                    {
                        std::string text;
                        text.reserve(decoded.size());
                        for (size_t i = 0; i < decoded.size(); ++i)
                        {
                            if (decoded[i] == '\r')
                            {
                                if (i + 1 < decoded.size() && decoded[i + 1] == '\n') continue;
                                text += '\n';
                            }
                            else
                            {
                                text += decoded[i];
                            }
                        }
                        x.text = text;
                    }
                    break;
                }
            }
        }
        catch (const dlib::pdf_error& e)
        {
            const std::string what = e.what();
            x.reason = what.find("encrypted") != std::string::npos ? "protected" : "unreadable";
            x.text.clear();
            return x;
        }
        catch (...)
        {
            x.reason = "unreadable";
            x.text.clear();
            return x;
        }
        if (x.text.find_first_not_of(" \t\r\n") == std::string::npos)
        {
            x.text.clear();
            x.reason = "empty";
        }
        return x;
    }

    text_verdict filter_text(std::string& text, const effective_policy& policy)
    {
        text_verdict v;
        std::vector<dlib::secret_match> secrets = dlib::find_secrets(text);
        if (!secrets.empty())
        {
            std::sort(secrets.begin(), secrets.end(),
                [](const dlib::secret_match& a, const dlib::secret_match& b) { return a.begin < b.begin; });
            std::string kept;
            size_t from = 0;
            for (const auto& s : secrets)
            {
                if (s.end <= from || s.begin >= text.size()) continue;
                const size_t b = std::max(from, s.begin);
                kept.append(text, from, b - from);
                from = std::min(text.size(), s.end);
                ++v.secrets;
            }
            kept.append(text, from, std::string::npos);
            text.swap(kept);
        }
        const dlib::text_quality q = dlib::measure_text_quality(text);
        v.characters = static_cast<long long>(q.characters);
        v.letter_share = q.letter_share;
        v.repetition = std::max(q.repeated_line_share, q.repeated_ngram_share);
        v.language = dlib::identify_language(text);
        if (q.words == 0) v.reason = "length";
        else if (policy.min_chars > 0 && v.characters < policy.min_chars) v.reason = "length";
        else if (policy.max_chars > 0 && v.characters > policy.max_chars) v.reason = "length";
        else if (v.letter_share < policy.min_letter_share) v.reason = "letters";
        else if (v.repetition > policy.max_repetition) v.reason = "repetition";
        else if (!policy.languages.empty() &&
                 std::find(policy.languages.begin(), policy.languages.end(), v.language) == policy.languages.end())
            v.reason = "language";
        return v;
    }

    std::string text_fingerprint(const std::string& text)
    {
        // The lowered copy of the words of the text goes once hashed.
        std::string lowered = lower_words(text);
        const std::string fingerprint = to_hex(sha256(lowered));
        wipe_text(lowered);
        return fingerprint;
    }

    std::string seal_corpus_document(const std::string& data_key, const std::string& session,
        const std::string& id, const std::string& text)
    {
        std::ostringstream out;
        dlib::write_corpus_document(out, text);
        const std::string nonce = random_bytes(12);
        const std::string aad = std::string(corpus_magic) + "\n" + session + "\n" + id;
        return corpus_magic + nonce + aead_seal(corpus_key(data_key), nonce, aad, out.str());
    }

    bool open_corpus_document(const std::string& data_key, const std::string& session, const std::string& id,
        const std::string& sealed, std::string& text)
    {
        text.clear();
        if (sealed.size() < 4 + 12 + 16 || sealed.compare(0, 4, corpus_magic) != 0) return false;
        const std::string aad = std::string(corpus_magic) + "\n" + session + "\n" + id;
        return aead_open(corpus_key(data_key), sealed.substr(4, 12), aad, sealed.substr(16), text);
    }

    std::string seal_dialogue_batch(const std::string& data_key, const std::string& session,
        const std::string& name, const std::string& bytes)
    {
        const std::string nonce = random_bytes(12);
        const std::string aad = std::string(dialogue_magic) + "\n" + session + "\n" + name;
        return dialogue_magic + nonce + aead_seal(dialogue_key(data_key), nonce, aad, bytes);
    }

    bool open_dialogue_batch(const std::string& data_key, const std::string& session, const std::string& name,
        const std::string& sealed, std::string& bytes)
    {
        bytes.clear();
        if (sealed.size() < 4 + 12 + 16 || sealed.compare(0, 4, dialogue_magic) != 0)
            return false;
        const std::string aad = std::string(dialogue_magic) + "\n" + session + "\n" + name;
        return aead_open(dialogue_key(data_key), sealed.substr(4, 12), aad, sealed.substr(16), bytes);
    }

    namespace
    {
        // A stream over the bytes of a string, which it reads without a copy of its own.
        struct view_buffer : std::streambuf
        {
            explicit view_buffer(std::string& s)
            {
                char* begin = s.empty() ? nullptr : &s[0];
                setg(begin, begin, begin + s.size());
            }
        };
    }

    std::vector<std::string> corpus_documents(const std::string& data_key, const std::string& session,
        const std::string& id, const std::string& sealed)
    {
        std::string text;
        std::vector<std::string> documents;
        if (!open_corpus_document(data_key, session, id, sealed, text)) return documents;
        // The opened bytes are read in place and wiped once split into documents.
        {
            view_buffer view(text);
            std::istream in(&view);
            dlib::read_document_corpus(in, documents);
        }
        wipe_text(text);
        return documents;
    }

    json document_entry::to_json() const
    {
        json j = json::object();
        j["path"] = path;
        j["size"] = static_cast<unsigned long long>(size);
        j["modified"] = static_cast<long long>(modified);
        j["decision"] = decision;
        j["reason"] = reason;
        j["language"] = language;
        j["fingerprint"] = fingerprint;
        j["characters"] = characters;
        j["secrets"] = static_cast<unsigned long long>(secrets);
        if (!origin.empty())
            j["origin"] = origin;
        if (!writer.empty())
            j["writer"] = writer;
        if (!signature.empty())
            j["signature"] = signature;
        if (!original.empty())
            j["original"] = original;
        if (!original_text.empty())
            j["original_text"] = original_text;
        return j;
    }

    document_entry document_entry::from_json(const json& value)
    {
        document_entry e;
        strict_object o(value, "entry");
        e.path = o.text("path", 32768);
        e.size = static_cast<uint64_t>(o.integer("size", 0, 1ll << 50));
        e.modified = o.integer("modified", -(1ll << 40), 1ll << 40);
        e.decision = o.choice("decision", {"used", "excluded"});
        e.reason = o.token("reason", 64);
        e.language = o.token("language", 8);
        e.fingerprint = o.token("fingerprint", 64);
        e.characters = o.integer("characters", 0, 1ll << 40);
        e.secrets = static_cast<size_t>(o.integer("secrets", 0, 1ll << 40));
        if (o.has("origin"))
            e.origin = o.choice("origin", {"computer", "import"});
        if (o.has("writer"))
            e.writer = o.token("writer", 128);
        if (o.has("signature"))
            e.signature = o.hex("signature", 2 * dlib::minhash_size);
        if (o.has("original"))
            e.original = o.hex("original", 32);
        if (o.has("original_text"))
            e.original_text = o.token("original_text", 64);
        o.done();
        return e;
    }

    corpus_builder::corpus_builder(journal& j, workspace& ws, const std::string& session, const std::string& data_key,
        const std::string& journal_key, const effective_policy& policy) :
        j_(j), ws_(ws), session_(session), data_key_(data_key), policy_(policy)
    {
        entry_key_ = hkdf_sha256(journal_key, session, "albireo-training document entry", 32);
        id_key_ = hkdf_sha256(journal_key, session, "albireo-training document id", 32);
        walk_key_ = hkdf_sha256(journal_key, session, "albireo-training walk listing", 32);
    }

    std::string corpus_builder::seal_walk(long long part, const std::string& listing, const std::string& text) const
    {
        const std::string nonce = random_bytes(12);
        const std::string aad = std::string(walk_magic) + "\n" + session_ + "\n" + std::to_string(part) + "\n" +
            listing;
        return walk_magic + nonce + aead_seal(walk_key_, nonce, aad, text);
    }

    bool corpus_builder::open_walk(long long part, const std::string& listing, const std::string& sealed,
        std::string& text) const
    {
        if (sealed.size() < 4 + 12 + 16 || sealed.compare(0, 4, walk_magic) != 0) return false;
        const std::string aad = std::string(walk_magic) + "\n" + session_ + "\n" + std::to_string(part) + "\n" +
            listing;
        return aead_open(walk_key_, sealed.substr(4, 12), aad, sealed.substr(16), text);
    }

    std::string walk_digest(const inventory_scope& scope, const effective_policy& policy)
    {
        json j = json::object();
        json roots = json::array(), excluded = json::array();
        for (const std::string& r : scope.roots)
            roots.push_back(r);
        for (const std::string& e : scope.excluded)
            excluded.push_back(e);
        j["roots"] = roots;
        j["excluded"] = excluded;
        j["max_depth"] = static_cast<unsigned long long>(scope.max_depth);
        j["max_files"] = static_cast<unsigned long long>(scope.max_files);
        j["policy"] = policy.to_json();
        return to_hex(sha256("albireo-training walk\n" + j.dump()));
    }

    std::string corpus_builder::document_id(const std::string& path) const
    {
        return to_hex(hmac_sha256(id_key_, path));
    }

    std::string corpus_builder::corpus_path(const std::string& id) const
    {
        return "corpus/" + session_ + "/" + id;
    }

    std::string corpus_builder::seal_entry(const std::string& id, const document_entry& e) const
    {
        const std::string nonce = random_bytes(12);
        const std::string aad = std::string(entry_magic) + "\n" + session_ + "\n" + id;
        return entry_magic + nonce + aead_seal(entry_key_, nonce, aad, e.to_json().dump());
    }

    bool corpus_builder::open_entry(const std::string& id, const std::string& sealed, document_entry& e) const
    {
        if (sealed.size() < 4 + 12 + 16 || sealed.compare(0, 4, entry_magic) != 0) return false;
        std::string plain;
        const std::string aad = std::string(entry_magic) + "\n" + session_ + "\n" + id;
        if (!aead_open(entry_key_, sealed.substr(4, 12), aad, sealed.substr(16), plain)) return false;
        try
        {
            e = document_entry::from_json(parse_canonical(plain, 1 << 20));
            return true;
        }
        catch (...)
        {
            return false;
        }
    }

    void corpus_builder::record(const std::string& id, const document_entry& e, int64_t now)
    {
        document_record r;
        r.session = session_;
        r.id = id;
        r.entry = seal_entry(id, e);
        r.used = e.decision == "used";
        r.updated = now;
        j_.put_document(r);
    }

    void corpus_builder::drop(const std::string& id, bool in_corpus)
    {
        if (!in_corpus) return;
        file_entry f;
        if (j_.find_file(corpus_path(id), f)) ws_.remove_file(corpus_path(id));
    }

    corpus_builder::counts corpus_builder::update(const inventory_scope& scope, int64_t now, const reader& read,
        const pseudonymizer& pseudo, const std::string& writer, const readiness& ready,
        const std::function<bool()>& stopped)
    {
        const effective_policy walked = walked_policy();
        return update([&](const visitor& visit) {
            // The walk of the computer never enters the import folder, which has a walk of its own
            // with the families the session allows.
            inventory_scope computer = scope;
            if (!walked.import_folder.empty())
                computer.excluded.push_back(walked.import_folder);
            walk_inventory(computer, walked, now, visit);
            if (!walked.import_folder.empty())
            {
                inventory_scope import = scope;
                import.roots = { walked.import_folder };
                import.excluded.erase(std::remove(import.excluded.begin(), import.excluded.end(),
                    walked.import_folder), import.excluded.end());
                effective_policy p = walked;
                p.families = walked.import_families;
                walk_inventory(import, p, now, visit);
            }
        }, now, read, pseudo, writer, ready, stopped);
    }

    corpus_builder::counts corpus_builder::update(const walker& walk, int64_t now, const reader& read,
        const pseudonymizer& pseudo, const std::string& writer, const readiness& ready,
        const std::function<bool()>& stopped)
    {
        return run([&walk](const walk_mark&, const visitor& visit) { walk(visit); }, std::string(), now, read, pseudo,
            writer, ready, stopped);
    }

    corpus_builder::counts corpus_builder::update(const resumable_walker& walk, const std::string& digest, int64_t now,
        const reader& read, const pseudonymizer& pseudo, const std::string& writer, const readiness& ready,
        const std::function<bool()>& stopped)
    {
        // A digest that names nothing still keeps the listing apart from those of the other walkers.
        return run(walk, "resumable\n" + digest, now, read, pseudo, writer, ready, stopped);
    }

    corpus_builder::counts corpus_builder::run(const resumable_walker& walk, const std::string& digest, int64_t now,
        const reader& read, const pseudonymizer& pseudo, const std::string& writer, const readiness& ready,
        const std::function<bool()>& stopped)
    {
        // The policy with the folders of the account whose documents this update reads (set_folders()).
        const effective_policy walked = walked_policy();
        const bool resumable = !digest.empty();
        counts c;
        std::map<std::string, document_record> known;
        std::map<std::string, document_entry> entries;
        std::map<std::string, std::string> fingerprints;   // of the documents in the corpus
        std::set<std::string> in_corpus;                    // the documents in the corpus (0.15.0)
        for (const auto& r : j_.documents(session_))
        {
            known[r.id] = r;
            if (r.used)
                in_corpus.insert(r.id);
            document_entry e;
            if (open_entry(r.id, r.entry, e))
            {
                entries[r.id] = e;
                if (r.used) fingerprints[e.fingerprint] = r.id;
            }
        }
        std::set<std::string> seen;
        // The bytes the corpus holds, against its share of the workspace.
        long long corpus_bytes = 0;
        // The bytes of the documents alone, beside the stores of a session under corpus/ (0.11.0).
        long long document_bytes = 0;
        const std::string documents_at = "corpus/" + session_ + "/";
        const auto stored = [this](const std::string& id) {
            file_entry f;
            return j_.find_file(corpus_path(id), f) ? std::max(f.planned, f.size) : 0LL;
        };
        // The files of the corpus the registry names, and those the workspace holds whole.
        std::set<std::string> registered, held;
        for (const auto& f : j_.files(session_))
            if (f.path.compare(0, 7, "corpus/") == 0)
            {
                corpus_bytes += std::max(f.planned, f.size);
                if (f.path.compare(0, documents_at.size(), documents_at) == 0 &&
                        f.path.find('/', documents_at.size()) == std::string::npos)
                    document_bytes += std::max(f.planned, f.size);
                registered.insert(f.path);
                if (f.complete)
                    held.insert(f.path);
            }
        // Removes the file of a document from the registry and the workspace; false when the workspace cannot remove
        // it (held by another process), which a later inventory tries again.
        const auto drop_file = [&](const std::string& id) {
            try
            {
                const long long left = stored(id);
                drop(id, true);
                corpus_bytes -= left;
                document_bytes -= left;
                registered.erase(corpus_path(id));
                return true;
            }
            catch (const workspace_error&)
            {
                return false;
            }
        };

        // The inventory first, then the reading: a collector answers one request at a time.
        std::vector<std::pair<file_facts, std::string>> listed;
        /*
            The listing of an inventory under way (0.15.0): a resumable walk takes the listing a stopped inventory of
            the same digest sealed, within walk_resume_seconds and three resumptions, and walks only after its last
            file, or decides from the files it counted decided once its walk was done. Any other listing goes.
        */
        json state = json::object();
        bool walked_before = false;
        size_t decided_before = 0;
        long long parts = 0;
        {
            // The parts read one at a time; a walker that does not resume only learns whether any are left.
            const long long held_parts = j_.walk_part_count(session_);
            bool taken = false;
            std::string sealed, text;
            if (resumable && held_parts > 0 && j_.walk_part(session_, 0, sealed) &&
                    open_walk(0, std::string(), sealed, text))
            {
                try
                {
                    const json held = parse_canonical(text, 1 << 16);
                    const long long started = held["started"].as_int(0);
                    const std::string listing = held["listing"].as_string();
                    parts = held["parts"].as_int(0);
                    taken = held["digest"].as_string() == digest && now - started < walk_resume_seconds &&
                        started - now < walk_resume_seconds && held["resumes"].as_int(0) < 3 && parts >= 0 &&
                        parts + 1 == held_parts && listing.size() == 32;
                    for (long long k = 1; taken && k <= parts; ++k)
                    {
                        std::string files;
                        taken = j_.walk_part(session_, k, sealed) && open_walk(k, listing, sealed, files);
                        if (!taken)
                            break;
                        const json list = parse_canonical(files, 160u << 20, 3,
                            8 * std::max(part_files_, walk_part_files) + 8);
                        for (const json& a : list.elements())
                        {
                            file_facts f;
                            std::string why;
                            taken = taken && listing_of(a, f, why);
                            if (taken)
                                listed.emplace_back(f, why);
                        }
                        wipe_text(files);
                    }
                    if (taken && static_cast<size_t>(held["files"].as_int(-1)) == listed.size())
                    {
                        state = held;
                        walked_before = held["walked"].as_bool(false);
                        decided_before = std::min(listed.size(), static_cast<size_t>(held["decided"].as_int(0)));
                        state["resumes"] = held["resumes"].as_int(0) + 1;
                        // Counted at once: a resumption that fails over and over gives way to a new walk.
                        j_.put_walk(session_, {{0, seal_walk(0, std::string(), state.dump())}});
                    }
                    else
                    {
                        taken = false;
                    }
                }
                catch (const std::exception&)
                {
                    taken = false;
                }
                wipe_text(text);
            }
            if (!taken)
            {
                listed.clear();
                parts = 0;
                if (held_parts > 0)
                    j_.erase_walk(session_);
                state = json::object();
                state["digest"] = digest;
                // The random name of the listing, which binds its parts together.
                state["listing"] = to_hex(random_bytes(16));
                state["started"] = static_cast<long long>(now);
                state["walked"] = false;
                state["files"] = 0;
                state["parts"] = 0;
                state["decided"] = 0;
                state["resumes"] = 0;
            }
        }
        // A listing taken up, which the progress tells from the end of the walk on.
        c.resumed = listed.size();
        c.resumed_walked = walked_before;
        // The files listed since the last part sealed go as one more part, with the state, in one transaction.
        size_t sealed_files = listed.size();
        const auto seal_part = [&](bool whole) {
            std::vector<std::pair<long long, std::string>> out;
            if (listed.size() > sealed_files)
            {
                json files = json::array();
                for (size_t k = sealed_files; k < listed.size(); ++k)
                    files.push_back(listing_json(listed[k].first, listed[k].second));
                ++parts;
                std::string text = files.dump();
                out.emplace_back(parts, seal_walk(parts, state["listing"].as_string(), text));
                wipe_text(text);
            }
            state["files"] = static_cast<unsigned long long>(listed.size());
            state["parts"] = parts;
            state["walked"] = whole;
            out.emplace_back(0, seal_walk(0, std::string(), state.dump()));
            j_.put_walk(session_, out);
            sealed_files = listed.size();
        };
        if (!walked_before)
        {
            walk_mark from;
            if (!listed.empty())
            {
                from.walk = listed.back().first.walk;
                from.root = listed.back().first.root;
                from.path = listed.back().first.path;
                from.listed = listed.size();
                for (const auto& item : listed)
                    from.walk_listed += item.first.walk == from.walk ? 1 : 0;
            }
            walk(from, [&](const file_facts& f, const std::string& why) {
                listed.emplace_back(f, why);
                if (resumable && listed.size() - sealed_files >= part_files_)
                    seal_part(false);
                return true;
            });
            if (resumable)
                seal_part(true);
        }
        /*
            The changes of a document run under the lock of the changes (set_commit_lock(), 0.11.0), and the progress
            is told outside it: what the corpus holds so far, which a reader of the corpus may take meanwhile.
        */
        const auto commit = [this] {
            return commit_ ? std::unique_lock<std::mutex>(*commit_) : std::unique_lock<std::mutex>();
        };
        for (const auto& k : known)
            if (k.second.used) ++c.used;
        c.listed = listed.size();
        const auto tell = [&] {
            c.corpus_bytes = corpus_bytes;
            c.document_bytes = document_bytes;
            if (progress_)
                progress_(c);
        };
        /*
            A listing taken up whose walk had ended says so before its removals, which a reader of the corpus then
            counts as those of a whole walk even when one of them fails (0.15.0); that report tells nothing else.
        */
        if (walked_before)
        {
            c.before_removals = true;
            tell();
            c.before_removals = false;
        }
        /*
            The documents the walk no longer lists leave the corpus before any reading (0.11.0): the walk is whole once
            it returned, so that a stop during the reading keeps their removal, and a reader of the corpus loses them
            at once rather than at the end of a long reading; their texts no longer count as the originals of the
            duplicates the reading finds. One whose file the workspace cannot remove stays recorded out of the corpus,
            so that the next inventory tries again.
        */
        std::set<std::string> listed_ids;
        for (const auto& item : listed)
            listed_ids.insert(document_id(item.first.path));
        for (const auto& k : known)
        {
            if (listed_ids.count(k.first)) continue;
            const auto e = entries.find(k.first);
            const std::unique_lock<std::mutex> changing = commit();
            if (k.second.used)
            {
                ++c.removed;
                --c.used;
                in_corpus.erase(k.first);
                if (e != entries.end())
                {
                    const auto same = fingerprints.find(e->second.fingerprint);
                    if (same != fingerprints.end() && same->second == k.first)
                        fingerprints.erase(same);
                }
            }
            if (!(k.second.used || registered.count(corpus_path(k.first))) || drop_file(k.first))
            {
                j_.forget_document(session_, k.first);
                continue;
            }
            if (e != entries.end())
            {
                document_entry kept = e->second;
                kept.decision = "excluded";
                kept.reason = "budget";
                record(k.first, kept, now);
            }
            else if (k.second.used)
            {
                // An entry that does not open keeps its sealed form, out of the corpus all the same.
                document_record r = k.second;
                r.used = false;
                r.updated = now;
                j_.put_document(r);
            }
        }
        tell();

        /*
            The near duplicates (0.15.0): the documents of the corpus by their signatures, numbered in the index, so
            that a document read whose text resembles one of them stays out of the corpus.
        */
        dlib::near_duplicate_index resembling(near_ > 0 ? near_ : 1.0);
        std::vector<std::string> near_ids;
        // The fingerprint of the text of each document of the index, which the entry of its near duplicates keeps.
        std::vector<std::string> near_texts;
        std::map<std::string, unsigned long> near_numbers;
        const auto near_number = [&](const std::string& id, const std::string& fingerprint) {
            const auto it = near_numbers.find(id);
            if (it != near_numbers.end())
            {
                near_texts[it->second] = fingerprint;
                return it->second;
            }
            near_ids.push_back(id);
            near_texts.push_back(fingerprint);
            return near_numbers[id] = static_cast<unsigned long>(near_ids.size() - 1);
        };
        for (const std::string& id : in_corpus)
        {
            const auto e = entries.find(id);
            std::vector<uint16_t> values;
            if (near_ > 0 && e != entries.end() && signature_values(e->second.signature, values))
                resembling.add(near_number(id, e->second.fingerprint), values);
        }
        /*
            A document of the corpus kept from an earlier release, without signature, takes it from its sealed text: it
            stays in the corpus with it, or leaves it as the near duplicate of a document of the corpus (true then). A
            text that cannot be read now, or a file that the workspace cannot remove, waits for the next inventory.
        */
        const auto sign_kept = [&](const std::string& id, const document_entry& kept) {
            std::vector<std::string> texts;
            try
            {
                const long long bytes = stored(id);
                if (bytes <= 0)
                    return false;
                texts = corpus_documents(data_key_, session_, id, ws_.read_file(corpus_path(id), bytes));
            }
            catch (const std::exception&)
            {
                return false;
            }
            std::vector<uint16_t> values;
            if (texts.size() == 1)
                values = dlib::text_minhash(texts[0]);
            for (std::string& t : texts)
                wipe_text(t);
            if (values.empty())
                return false;
            document_entry e = kept;
            unsigned long other = 0;
            const std::unique_lock<std::mutex> changing = commit();
            if (resembling.find(values, other) && near_ids[other] != id)
            {
                if (!drop_file(id))
                    return false;
                e.decision = "excluded";
                e.reason = "near_duplicate";
                e.original = near_ids[other];
                e.original_text = near_texts[other];
                e.signature.clear();
                --c.used;
                ++c.removed;
                ++c.excluded;
                ++c.reasons[e.reason];
                ++c.aside[e.reason];
                in_corpus.erase(id);
                const auto same = fingerprints.find(kept.fingerprint);
                if (same != fingerprints.end() && same->second == id)
                    fingerprints.erase(same);
                record(id, e, now);
                return true;
            }
            e.signature = signature_text(values);
            resembling.add(near_number(id, kept.fingerprint), values);
            record(id, e, now);
            return false;
        };

        /*
            The count of the files decided, which a resumable inventory seals once a minute at most and each
            walk_part_files files (0.15.0): a resumption decides from there, what was decided before it standing.
        */
        std::chrono::steady_clock::time_point counted_at = std::chrono::steady_clock::now();
        size_t counted = decided_before;
        const auto count_decided = [&](size_t decided) {
            if (!resumable || decided == counted || (decided - counted < part_files_ &&
                    std::chrono::steady_clock::now() - counted_at < std::chrono::seconds(60)))
                return;
            state["decided"] = static_cast<unsigned long long>(decided);
            j_.put_walk(session_, {{0, seal_walk(0, std::string(), state.dump())}});
            counted = decided;
            counted_at = std::chrono::steady_clock::now();
        };
        for (size_t at = 0; at < listed.size(); ++at)
        {
            const auto& item = listed[at];
            // The files a stopped inventory decided keep their decisions, those set aside counted as such.
            if (at < decided_before)
            {
                const std::string id = document_id(item.first.path);
                ++c.examined;
                const auto old = entries.find(id);
                if (seen.insert(id).second && old != entries.end() && old->second.decision == "excluded")
                    ++c.aside[old->second.reason];
                if (at + 1 == decided_before)
                    tell();
                continue;
            }
            count_decided(at);
            // A stop ends the inventory at this document, as a reader that stops does (0.10.0).
            if (stopped && stopped())
                throw inventory_stopped("the inventory stops");
            const file_facts& f = item.first;
            const std::string& why = item.second;
            const std::string id = document_id(f.path);
            ++c.examined;
            if (!seen.insert(id).second)
            {
                tell();
                continue;
            }
            const auto k = known.find(id);
            const auto old = entries.find(id);
            const bool was_used = k != known.end() && k->second.used;
            // A document set aside for a reason that passes (Pseudalis away, the workspace full) is read again,
            // and so is one that another writer pseudonymized.
            const bool passing = old != entries.end() && ((old->second.decision == "excluded" &&
                (old->second.reason == "pseudonymization" || old->second.reason == "budget" ||
                 old->second.reason == "recent" || old->second.reason == "changing")) ||
                (old->second.decision == "used" && !writer.empty() && !old->second.writer.empty() &&
                 old->second.writer != writer));
            // A document of the corpus whose file the workspace no longer holds whole (a purge of its area, a write
            // cut short) is read again, and so is a document out of the corpus whose file the registry still names.
            const bool lost = was_used && !held.count(corpus_path(id));
            const bool stale = !was_used && registered.count(corpus_path(id)) > 0;
            // The provenance of the document: an account that moves its import folder has its documents read again
            // under the pseudonymization of their new provenance (D20), an entry without one being of the computer.
            const bool imported = !walked.import_folder.empty() && path_within(f.path, walked.import_folder);
            const std::string origin = imported ? "import" : "computer";
            const bool moved = old != entries.end() && (old->second.origin.empty() ? std::string("computer") :
                old->second.origin) != origin;
            // A duplicate whose original left the corpus is read again, to take its place (0.11.0).
            const bool orphan = old != entries.end() && old->second.decision == "excluded" &&
                old->second.reason == "duplicate" && !old->second.fingerprint.empty() &&
                fingerprints.count(old->second.fingerprint) == 0;
            /*
                So is a near duplicate whose document left the corpus, or holds another text than the one it was
                compared with (read again since, a text that may no longer resemble it), and any once the near
                duplicates are kept (0.15.0). A document read again later in the same inventory as its near duplicate
                is found at the next one.
            */
            const bool near_orphan = old != entries.end() && old->second.decision == "excluded" &&
                old->second.reason == "near_duplicate" && (near_ <= 0 || in_corpus.count(old->second.original) == 0 ||
                [&] {
                    const auto same = fingerprints.find(old->second.original_text);
                    return same == fingerprints.end() || same->second != old->second.original;
                }());
            if (old != entries.end() && old->second.size == f.size && old->second.modified == f.modified &&
                old->second.path == f.path && (why.empty() || old->second.decision == "excluded") && !passing &&
                !lost && !stale && !moved && !orphan && !near_orphan)
            {
                // A document of the corpus kept from an earlier release takes its signature (0.15.0).
                if (near_ > 0 && old->second.decision == "used" && old->second.signature.empty() &&
                        sign_kept(id, old->second))
                {
                    tell();
                    continue;
                }
                ++c.unchanged;
                if (old->second.decision == "excluded")
                    ++c.aside[old->second.reason];
                tell();
                continue;
            }
            // A document of the corpus read again no longer counts among the texts a document read may resemble.
            if (was_used && near_numbers.count(id))
                resembling.remove(near_numbers[id]);
            document_entry e;
            e.path = f.path;
            e.size = f.size;
            e.modified = f.modified;
            e.origin = origin;
            // The pseudonymization of the provenance of the document: the import folder of the user
            // follows its own, a document of the computer the stricter of the computer and the master.
            const bool pseudonymized = imported ? walked.import_pseudonymize : walked.pseudonymize;
            std::string reason = why;
            // A document a program wrote a moment ago waits until its writing settled (0.14.0).
            if (reason.empty() && settle_ > 0 && now - f.modified < settle_ && f.modified <= now + settle_)
                reason = "recent";
            // A document to pseudonymize waits unread while the pseudonymizer does not work (Pseudalis away).
            if (reason.empty() && pseudonymized && ready && !ready()) reason = "pseudonymization";
            std::string text;
            if (reason.empty())
            {
                try
                {
                    extraction x = read(f);
                    reason = x.reason;
                    text.swap(x.text);
                }
                catch (const inventory_stopped&)
                {
                    // The inventory stops here: what it decided stays, the documents the walk no longer listed having
                    // left before the reading.
                    throw;
                }
                catch (...)
                {
                    // A reading that failed because the inventory was stopped meanwhile leaves the document as it
                    // was (0.10.0); any other failure makes it unreadable.
                    if (stopped && stopped())
                        throw inventory_stopped("the inventory was stopped");
                    reason = "unreadable";
                }
            }
            if (reason.empty())
            {
                const text_verdict v = filter_text(text, walked);
                reason = v.reason;
                e.language = v.language;
                e.characters = v.characters;
                e.secrets = v.secrets;
            }
            if (reason.empty())
            {
                e.fingerprint = text_fingerprint(text);
                const auto same = fingerprints.find(e.fingerprint);
                if (same != fingerprints.end() && same->second != id) reason = "duplicate";
            }
            if (reason.empty() && pseudonymized && !(pseudo && pseudo(text, id, e.writer)))
            {
                reason = "pseudonymization";
                e.writer.clear();
            }
            // The near duplicates, on the text the corpus would hold (0.15.0).
            std::vector<uint16_t> values;
            if (reason.empty() && near_ > 0)
            {
                values = dlib::text_minhash(text);
                unsigned long other = 0;
                if (resembling.find(values, other))
                {
                    reason = "near_duplicate";
                    e.original = near_ids[other];
                    e.original_text = near_texts[other];
                }
                else
                {
                    e.signature = signature_text(values);
                }
            }
            // The sealed text of a document kept, made before the lock of the changes.
            const std::string sealed = reason.empty() ? seal_corpus_document(data_key_, session_, id, text) :
                std::string();
            {
                const std::unique_lock<std::mutex> changing = commit();
                // The file the registry names for the document, whole or cut short, goes first: the registry names a
                // path once. A file the workspace cannot remove (held by another process) keeps the document out of
                // the corpus, its file still named, so that the next inventory tries again; the inventory never
                // stops on it.
                if (was_used || stale)
                {
                    if (!drop_file(id) && reason.empty())
                        reason = "budget";
                    if (was_used && old != entries.end()) fingerprints.erase(old->second.fingerprint);
                }
                if (reason.empty())
                {
                    const long long share = share_.load();
                    if (share > 0 && corpus_bytes + static_cast<long long>(sealed.size()) > share)
                    {
                        reason = "budget";
                    }
                    else
                    {
                        try
                        {
                            ws_.write_file(session_, corpus_path(id), sealed);
                            corpus_bytes += static_cast<long long>(sealed.size());
                            document_bytes += static_cast<long long>(sealed.size());
                            c.added_bytes += static_cast<long long>(sealed.size());
                        }
                        catch (const workspace_error&)
                        {
                            // A write that failed once its entry was made leaves that entry, which the share counts
                            // and the next inventory removes.
                            const long long left = stored(id);
                            corpus_bytes += left;
                            document_bytes += left;
                            if (left > 0) registered.insert(corpus_path(id));
                            reason = "budget";
                        }
                    }
                }
                if (reason.empty())
                {
                    e.decision = "used";
                    fingerprints[e.fingerprint] = id;
                    in_corpus.insert(id);
                    if (!values.empty())
                        resembling.add(near_number(id, e.fingerprint), values);
                    ++c.added;
                    if (!was_used) ++c.used;
                    // Kept again under the pseudonymization of another provenance: its former text, perhaps in clear,
                    // leaves what the worker holds at its next call once the revision grew (student_corpus::step()).
                    if (was_used && moved)
                        ++c.replaced;
                }
                else
                {
                    e.decision = "excluded";
                    e.reason = reason;
                    e.signature.clear();
                    in_corpus.erase(id);
                    ++c.excluded;
                    ++c.reasons[reason];
                    ++c.aside[reason];
                    if (was_used)
                    {
                        ++c.removed;
                        --c.used;
                    }
                }
                // A document set aside again as it was (unread while Pseudalis is away) costs the journal no write.
                const bool same = old != entries.end() && old->second.decision == e.decision &&
                    old->second.reason == e.reason && old->second.path == e.path && old->second.size == e.size &&
                    old->second.modified == e.modified && old->second.origin == e.origin &&
                    old->second.language == e.language && old->second.fingerprint == e.fingerprint &&
                    old->second.characters == e.characters && old->second.secrets == e.secrets &&
                    old->second.writer == e.writer && old->second.signature == e.signature &&
                    old->second.original == e.original && old->second.original_text == e.original_text;
                if (!same) record(id, e, now);
            }
            tell();
        }

        // The inventory ended: its listing goes (0.15.0).
        if (resumable)
            j_.erase_walk(session_);
        // A file of the corpus that no document names (a stop between its write and its record) goes too, or at a
        // later inventory when the workspace cannot remove it yet.
        for (const std::string& path : std::set<std::string>(registered))
        {
            const std::string id = path.substr(path.find_last_of('/') + 1);
            if (path == corpus_path(id) && !seen.count(id) && !known.count(id))
            {
                const std::unique_lock<std::mutex> changing = commit();
                drop_file(id);
            }
        }
        c.used = 0;
        for (const auto& r : j_.documents(session_))
            if (r.used) ++c.used;
        tell();
        return c;
    }

    std::vector<document_entry> corpus_builder::entries()
    {
        std::vector<document_entry> out;
        for (const auto& r : j_.documents(session_))
        {
            document_entry e;
            if (open_entry(r.id, r.entry, e)) out.push_back(e);
        }
        return out;
    }

    std::vector<std::string> corpus_builder::corpus_files()
    {
        std::vector<std::string> out;
        for (const auto& r : j_.documents(session_))
            if (r.used) out.push_back(corpus_path(r.id));
        return out;
    }

    std::vector<std::string> corpus_builder::corpus_files(const std::vector<std::string>& languages)
    {
        std::vector<std::string> out;
        for (const auto& r : j_.documents(session_))
        {
            if (!r.used)
                continue;
            // A document of another language than those given is left out; one whose entry tells none is kept.
            document_entry e;
            if (!languages.empty() && open_entry(r.id, r.entry, e) && !e.language.empty() &&
                    std::find(languages.begin(), languages.end(), e.language) == languages.end())
                continue;
            out.push_back(corpus_path(r.id));
        }
        return out;
    }
}
}
