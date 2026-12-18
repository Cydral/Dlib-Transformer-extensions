// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    Checks the fictive values of Pseudalis in the corpus of a student, in a scratch folder:
        test_pseudalis <scratch folder>
    A server of the test answers as the corpora of Pseudalis (/v1/corpus): it checks the
    administration token and the name of the caller, writes fictive values that depend on the
    corpus, answers busy for a while, forgets a corpus, refuses a deletion, and plays a Pseudalis
    without corpora. The client makes, writes and deletes corpora and names each failure by its
    code; the pseudonymizer makes the corpus of a session once, sends each document in pieces cut
    between its values under the keyed name of the document, makes a lost corpus again, after which
    the corpus builder reads again what the former corpus wrote; the deletion of a corpus waits in
    the journal while Pseudalis cannot delete it. A creation whose answer was lost leaves a corpus
    that the reconciliation finds in the list of Pseudalis and deletes; a purged session makes no
    corpus; after a failure, the documents that follow are set aside at once.

        test_pseudalis <scratch folder> --installed
    runs the same client against the Pseudalis installed on this computer (on Linux, the service
    whose data folder PSEUDALIS_HOME names): a corpus made, texts written with fictive values
    without their original values, the same values twice, other values in another corpus, the
    lines of a text cut in pieces kept, the corpus deleted and refused afterwards.
*/
#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif
#include <dlib/external/httplib/httplib.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "../../albireo/common/platform.h"
#include "../core/corpus.h"
#include "../core/inventory.h"
#include "../core/keys.h"
#include "../core/pseudonymize.h"
#include "../core/wire.h"

using namespace albireo;
using namespace albireo::training;

namespace
{
    int failures = 0;

    void check(bool ok, const std::string& what)
    {
        std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
        if (!ok) ++failures;
    }

    void write_bytes(const std::string& path, const std::string& data)
    {
        std::ofstream out(path, std::ios::binary);
        out << data;
    }

    const std::string token = "0123456789abcdef0123456789abcdef0123456789abcdef";

    class fake_pseudalis
    {
        /*!
            WHAT THIS OBJECT REPRESENTS
                The corpora of Pseudalis as the test needs them. The fictive value of "Jean Dupont"
                depends on the corpus: the first corpus made writes "Lucien Morel", the next ones
                "Paul Girard", "Marc Petit" and so on.
        !*/
    public:
        explicit fake_pseudalis(bool with_corpora = true) : with_corpora_(with_corpora)
        {
            if (with_corpora_)
            {
                srv_.Post("/v1/corpus", [this](const httplib::Request& q, httplib::Response& r) { create(q, r); });
                srv_.Post(R"(/v1/corpus/([0-9a-f]{32})/texts)",
                    [this](const httplib::Request& q, httplib::Response& r) { texts(q, r); });
                srv_.Delete(R"(/v1/corpus/([0-9a-f]{32}))",
                    [this](const httplib::Request& q, httplib::Response& r) { remove(q, r); });
                srv_.Get("/v1/corpora", [this](const httplib::Request& q, httplib::Response& r) { list(q, r); });
            }
            port_ = srv_.bind_to_any_port("127.0.0.1");
            thread_ = std::thread([this] { srv_.listen_after_bind(); });
            srv_.wait_until_ready();
        }

        ~fake_pseudalis()
        {
            srv_.stop();
            thread_.join();
        }

        std::string origin() const { return "http://127.0.0.1:" + std::to_string(port_); }

        std::mutex m;
        std::vector<json> settings;                 // of each corpus made
        std::map<std::string, std::string> names;   // corpus -> fictive value of "Jean Dupont"
        std::map<std::string, std::string> callers; // corpus -> the caller that made it
        std::set<std::string> deleted, forgotten;
        std::set<std::string> documents;            // the documents named by the texts
        std::vector<std::string> deletions;         // the corpora a DELETE named
        size_t requests = 0, largest_text = 0, texts_written = 0;
        int busy = 0;                               // 503 answers left
        bool refuse_deletion = false;
        bool refuse_list = false;
        std::atomic<int> create_delay_ms{0};       // how long a creation takes
        std::atomic<int> creations_begun{0};
        bool bad_headers = false;

    private:
        bool allowed(const httplib::Request& q, httplib::Response& r)
        {
            if (q.get_header_value("X-Pseudalis-Caller") != "albireo-training") bad_headers = true;
            if (q.get_header_value("X-Pseudalis-Admin") == token) return true;
            error(r, 401, "authentication");
            return false;
        }

        static void error(httplib::Response& r, int status, const std::string& code)
        {
            json j = json::object();
            j["error"] = "refused";
            j["code"] = code;
            r.status = status;
            r.set_content(j.dump(), "application/json");
        }

        void create(const httplib::Request& q, httplib::Response& r)
        {
            ++creations_begun;
            std::this_thread::sleep_for(std::chrono::milliseconds(create_delay_ms.load()));
            std::lock_guard<std::mutex> lock(m);
            ++requests;
            if (!allowed(q, r)) return;
            json body;
            if (!json::parse(q.body, body) || !body.is_object()) return error(r, 400, "bad_json");
            settings.push_back(body);
            const std::string id = random_hex(32);
            static const char* const fictive[] = {"Lucien Morel", "Paul Girard", "Marc Petit", "Louis Roux"};
            names[id] = fictive[std::min<size_t>(names.size(), 3)];
            callers[id] = q.get_header_value("X-Pseudalis-Caller");
            json j = json::object();
            j["corpus_id"] = id;
            j["key_created"] = true;
            r.status = 201;
            r.set_content(j.dump(), "application/json");
        }

        void texts(const httplib::Request& q, httplib::Response& r)
        {
            std::lock_guard<std::mutex> lock(m);
            ++requests;
            if (busy > 0)
            {
                --busy;
                r.set_header("Retry-After", "1");
                return error(r, 503, "busy");
            }
            if (!allowed(q, r)) return;
            const std::string id = q.matches[1].str();
            if (!names.count(id) || forgotten.count(id)) return error(r, 404, "corpus_unknown");
            if (deleted.count(id)) return error(r, 410, "corpus_deleted");
            json body;
            if (!json::parse(q.body, body) || body["substitutes"].str() != "fictive" || !body["texts"].is_array())
                return error(r, 400, "corpus_texts");
            json results = json::array();
            for (size_t k = 0; k < body["texts"].size(); ++k)
            {
                const json& t = body["texts"][k];
                std::string text = t["text"].str();
                largest_text = std::max(largest_text, text.size());
                documents.insert(t["document"].str());
                for (size_t at = text.find("Jean Dupont"); at != std::string::npos; at = text.find("Jean Dupont"))
                    text.replace(at, 11, names[id]);
                // A result that is no text, as a changed Pseudalis could give it back (0.19.0).
                for (size_t at = text.find("[binary]"); at != std::string::npos; at = text.find("[binary]"))
                    text.replace(at, 8, std::string("a\0b\xff", 4));
                json one = json::object();
                one["ref"] = t["ref"].str();
                one["text"] = text;
                one["counts"] = json::object();
                one["dropped"] = false;
                results.push_back(one);
                ++texts_written;
            }
            json j = json::object();
            j["results"] = results;
            r.set_content(j.dump(), "application/json");
        }

        void remove(const httplib::Request& q, httplib::Response& r)
        {
            std::lock_guard<std::mutex> lock(m);
            ++requests;
            if (!allowed(q, r)) return;
            const std::string id = q.matches[1].str();
            deletions.push_back(id);
            if (refuse_deletion) return error(r, 500, "corpus_key");
            if (!names.count(id) || forgotten.count(id)) return error(r, 404, "corpus_unknown");
            deleted.insert(id);
            json j = json::object();
            j["corpus_id"] = id;
            j["deleted"] = true;
            r.set_content(j.dump(), "application/json");
        }

        void list(const httplib::Request& q, httplib::Response& r)
        {
            std::lock_guard<std::mutex> lock(m);
            ++requests;
            if (!allowed(q, r)) return;
            if (refuse_list) return error(r, 500, "internal");
            json corpora = json::array();
            for (const auto& n : names)
            {
                if (forgotten.count(n.first)) continue;
                json one = json::object();
                one["corpus_id"] = n.first;
                one["caller"] = callers[n.first];
                one["account"] = "SYSTEM";
                one["texts"] = 0;
                one["deleted"] = deleted.count(n.first) ? std::string("2026-11-28T10:00:00Z") : std::string();
                corpora.push_back(one);
            }
            json j = json::object();
            j["corpora"] = corpora;
            j["callers"] = json::array();
            r.set_content(j.dump(), "application/json");
        }

        bool with_corpora_;
        httplib::Server srv_;
        int port_ = 0;
        std::thread thread_;
    };

    void test_settings_and_pieces()
    {
        effective_policy p = intersect(local_policy(), master_rules());
        fictive_settings s = fictive_settings_for(p, "it");
        check(s.languages == std::vector<std::string>({"it", "fr", "en", "de", "es"}) && s.keep_city &&
            s.date_shift_days == 180, "an open policy writes the five languages, the computer's first");
        p.languages = {"de", "nl", "fr"};
        p.keep_cities = false;
        p.date_shift_days = 4000;
        s = fictive_settings_for(p, "fr");
        check(s.languages == std::vector<std::string>({"fr", "de"}) && !s.keep_city && s.date_shift_days == 3650,
            "the languages of the policy that Pseudalis writes, the computer's first, the bound clamped");
        p.languages = {"nl"};
        check(fictive_settings_for(p, "nl").languages == std::vector<std::string>({"en"}),
            "a policy of languages Pseudalis does not write gets English names");
        const json j = s.to_json();
        check(j["sensitive_sentences"].str() == "generalize" && j["languages"].size() == 2,
            "the settings sent keep every text in the corpus");

        std::string text;
        for (int k = 0; k < 400; ++k) text += "Line " + std::to_string(k) + " of a long text, caf\xC3\xA9 au lait.\n";
        text += std::string(9000, 'x') + "\xC3\xA9\xC3\xA9" + std::string(9000, 'y');
        const std::vector<std::string> parts = fictive_pseudonymizer::pieces(text, 4096);
        std::string joined;
        bool bounded = true, lines = true, utf8 = true;
        for (size_t k = 0; k < parts.size(); ++k)
        {
            joined += parts[k];
            // A piece where no value ends grows to four pieces before a cut falls at the end of a character.
            bounded = bounded && parts[k].size() <= (k < 4 ? 4096u : 4u * 4096u) && !parts[k].empty();
            if (k + 1 < parts.size() && joined.size() < 400 * 40) lines = lines && parts[k].back() == '\n';
            utf8 = utf8 && (static_cast<unsigned char>(parts[k][0]) & 0xC0) != 0x80;
        }
        check(joined == text && bounded && lines && utf8 && parts.size() > 4,
            "the pieces of a text join to the text, cut at the ends of its lines, never within a character");
        check(fictive_pseudonymizer::pieces("", 4096).empty(), "an empty text has no piece");

        // Values near the place a piece would end: no cut falls inside them.
        const auto cuts_inside = [](const std::string& t, const std::string& value, size_t piece) {
            const size_t from = t.find(value);
            size_t at = 0;
            bool inside = false;
            const std::vector<std::string> parts = fictive_pseudonymizer::pieces(t, piece);
            for (size_t k = 0; k + 1 < parts.size(); ++k)
            {
                at += parts[k].size();
                inside = inside || (at > from && at < from + value.size());
            }
            return inside || from == std::string::npos;
        };
        bool whole = true;
        for (size_t shift = 0; shift < 64; shift += 7)
        {
            std::string paragraph;
            while (paragraph.size() < 4000 + shift) paragraph += "the reports were filed by the team ";
            paragraph += "call 06 12 34 56 78 now, as signed by M. Jean Dupont, manager of the account ";
            while (paragraph.size() < 12000) paragraph += "the reports were filed by the team ";
            whole = whole && !cuts_inside(paragraph, "06 12 34 56 78", 4096) &&
                !cuts_inside(paragraph, "M. Jean Dupont", 4096);
            std::string wrapped;
            while (wrapped.size() < 4030 + shift) wrapped += "The reports were filed by the team.\n";
            wrapped += "Account FR76 3000 6000\n0112 3456 7890 189 of the company\n";
            while (wrapped.size() < 12000) wrapped += "The reports were filed by the team.\n";
            whole = whole && !cuts_inside(wrapped, "FR76 3000 6000\n0112 3456 7890 189", 4096);
        }
        check(whole, "no cut falls inside a telephone, a name with its civility or an IBAN wrapped on two lines");

        // Tables and statements: a line is a record, and every cut falls between two records.
        const auto cuts = [](const std::string& t, size_t piece) {
            std::vector<size_t> out;
            size_t at = 0;
            const std::vector<std::string> parts = fictive_pseudonymizer::pieces(t, piece);
            for (size_t k = 0; k + 1 < parts.size(); ++k) out.push_back(at += parts[k].size());
            return out;
        };
        const auto between_records = [&](const std::string& t, size_t piece) {
            const std::vector<size_t> at = cuts(t, piece);
            bool ok = !at.empty();
            for (size_t c : at) ok = ok && t[c - 1] == '\n';
            return ok;
        };
        std::string csv, capitals, statement, initials;
        for (int k = 0; csv.size() < 40000; ++k)
            csv += std::to_string(k) + ";Dupont;Jean;06 12 34 56 78;FR76 3000 6000 0112 3456 7890 189;"
                "12 rue des Lilas;35000;Rennes\n";
        for (int k = 0; capitals.size() < 40000; ++k)
            capitals += std::to_string(k) + ",DUPONT,JEAN,06 12 34 56 78,FR76 3000 6000 0112 3456 7890 189,"
                "12 RUE DES LILAS,35000,RENNES,1 200,00\n";
        while (statement.size() < 40000)
            statement += "02/03\tVIR SEPA M. JEAN DUPONT FR76 3000 6000 0112 3456 7890 189\t1 200,00\n";
        while (initials.size() < 40000)
            initials += "The contract of the year was signed by J.\nDupont, manager of the company, and the "
                "reports were filed by the team.\n";
        bool records = between_records(csv, 4096) && between_records(capitals, 4096) &&
            between_records(statement, 4096);
        for (size_t c : cuts(initials, 4096)) records = records && c >= 6 && initials.compare(c - 6, 6, "team.\n") == 0;
        check(records, "the cuts of a table, of a statement and of lines ending with an initial fall between records");

        // A form whose values wrap after their label, a directory of addresses, data on one line.
        const auto inside_any = [&](const std::string& t, const std::vector<std::string>& values, size_t piece) {
            for (size_t c : cuts(t, piece))
                for (const auto& v : values)
                    for (size_t at = t.find(v); at != std::string::npos; at = t.find(v, at + 1))
                        if (c > at && c < at + v.size()) return true;
            return false;
        };
        std::string form, directory, data;
        while (form.size() < 40000)
            form += "Titulaire du compte\tM.\nDupont Jean\nIBAN\tFR76 3000 6000 0112\n3456 7890 189\n"
                "T\xC3\xA9l\xC3\xA9phone\t06 12 34\n56 78\nNom\tJEAN\nDUPONT\nVille\tRennes\n";
        while (directory.size() < 40000)
            directory += "M\xC3\xBCller GmbH, Hauptstr.\n12, 10115 Berlin\nDurand SA, 12 av.\nde la "
                "R\xC3\xA9publique, 75011 Paris\n";
        while (data.size() < 40000)
            data += "{\"nom\":\"Dupont\",\"adresse\":\"12 rue des Lilas\",\"tel\":\"06 12 34 56 78\",\"note\":"
                "\"un client, fid\xC3\xA8le },\"},";
        const bool whole_values =
            !inside_any(form, {"M.\nDupont", "FR76 3000 6000 0112\n3456 7890 189", "06 12 34\n56 78", "JEAN\nDUPONT"},
                4096) &&
            !inside_any(directory, {"Hauptstr.\n12, 10115 Berlin", "12 av.\nde la R\xC3\xA9publique"}, 4096) &&
            !inside_any(data, {"12 rue des Lilas", "06 12 34 56 78", "un client, fid\xC3\xA8le },"}, 4096) &&
            !cuts(data, 4096).empty();
        check(whole_values, "a form, a directory of addresses and data on one line keep their values whole");
    }

    void test_client()
    {
        fake_pseudalis f;
        pseudalis_corpora::endpoint_for_tests(f.origin(), token);
        pseudalis_corpora c(10);
        check(c.status()["found"].as_bool(), "the server of the test stands for Pseudalis");
        fictive_settings s;
        s.languages = {"fr", "en"};
        std::string id;
        pseudalis_corpora::result r = c.create(s, id);
        check(r.ok && id.size() == 32 && f.settings.size() == 1 && f.settings[0]["keep_city"].as_bool() &&
            f.settings[0]["date_shift_days"].as_int() == 180 && f.settings[0]["languages"].size() == 2 &&
            !f.bad_headers, "a corpus is made with its settings, the token and the name of the caller");
        std::vector<pseudalis_corpora::text> texts(2);
        texts[0].ref = "a";
        texts[0].text = "Jean Dupont signs.";
        texts[0].document = "d1";
        texts[1].ref = "b";
        texts[1].text = "Nothing personal.";
        r = c.write(id, texts);
        check(r.ok && texts[0].text == "Lucien Morel signs." && texts[1].text == "Nothing personal.",
            "a batch is written with the fictive values of its corpus");
        texts[1].text = "Some [binary] here.";
        r = c.write(id, texts);
        check(r.ok && texts[1].text == "Some a\xef\xbf\xbd" "b\xef\xbf\xbd here.",
            "a result of Pseudalis that is no text is taken in its text form");
        texts[1].text = "Nothing personal.";

        f.busy = 2;
        texts[0].text = "Jean Dupont again.";
        r = c.write(id, texts);
        check(r.ok && texts[0].text == "Lucien Morel again." && f.busy == 0, "a busy Pseudalis is waited for");
        {
            pseudalis_corpora impatient(1);
            f.busy = 5;
            texts[0].text = "Jean Dupont waits.";
            r = impatient.write(id, texts);
            check(!r.ok && r.code == "busy" && texts[0].text == "Jean Dupont waits.",
                "a Pseudalis busy beyond the wait leaves the texts as they were");
            f.busy = 0;
        }
        std::vector<pseudalis_corpora::text> none;
        check(c.write(id, none).code == "refused", "an empty batch is refused before it leaves");
        check(c.write("zz", texts).code == "refused", "an identifier out of its form is refused before it leaves");

        pseudalis_corpora::endpoint_for_tests(f.origin(), std::string(48, 'z'));
        r = c.write(id, texts);
        check(!r.ok && r.code == "no_token", "a wrong token is refused");
        pseudalis_corpora::endpoint_for_tests(f.origin(), "short");
        check(c.write(id, texts).code == "no_token", "a token too short never leaves");
        pseudalis_corpora::endpoint_for_tests(f.origin(), token);

        cancellable stop;
        stop.cancel();
        check(c.write(id, texts, &stop).code == "cancelled", "a cancelled request sends nothing");

        r = c.write(random_hex(32), texts);
        check(!r.ok && r.code == "unknown", "a corpus Pseudalis does not know is named so");
        check(c.remove(id).ok && f.deleted.count(id), "a corpus is deleted");
        r = c.write(id, texts);
        check(!r.ok && r.code == "deleted", "a deleted corpus writes nothing more");
        check(c.remove(random_hex(32)).ok, "deleting a corpus Pseudalis does not know leaves nothing to do");

        fake_pseudalis old(false);
        pseudalis_corpora::endpoint_for_tests(old.origin(), token);
        r = c.create(s, id);
        check(!r.ok && r.code == "outdated", "a Pseudalis without corpora is too old");
        pseudalis_corpora::endpoint_for_tests("http://127.0.0.1:9", token);
        r = c.create(s, id);
        check(!r.ok && r.code == "failed" && r.status == 0, "a Pseudalis that does not answer fails");
        pseudalis_corpora::endpoint_for_tests(std::string(), std::string());
    }

    std::string corpus_text(const std::string& data_key, const std::string& session, corpus_builder& b,
        workspace& ws)
    {
        std::string all;
        for (const auto& path : b.corpus_files())
        {
            const std::string id = path.substr(path.find_last_of('/') + 1);
            for (const auto& d : corpus_documents(data_key, session, id, ws.read_file(path, 1 << 24))) all += d + "\n";
        }
        return all;
    }

    void test_corpus(const std::string& work)
    {
        fake_pseudalis f;
        pseudalis_corpora::endpoint_for_tests(f.origin(), token);
        pseudalis_corpora corpora(10);

        const std::string root = join_path(work, "docs");
        make_dirs(root);
        const std::string body =
            "The annual report of the committee presents the results of the study, and it describes how the "
            "work was organized during the year with the help of the teams that took part in it.";
        write_bytes(join_path(root, "a.txt"), "Jean Dupont wrote this. " + std::string(body));
        write_bytes(join_path(root, "b.txt"), std::string(body) + " The minutes were taken by Jean Dupont.");
        std::string longer;
        for (int k = 0; k < 300; ++k)
            longer += "Paragraph " + std::to_string(k) + ": Jean Dupont reviewed the figures of the year. " + body +
                "\n";
        write_bytes(join_path(root, "c.txt"), longer);

        const std::string wsroot = join_path(work, "ws");
        const std::string install = to_hex(random_bytes(16));
        workspace::create(wsroot, install);
        journal j(join_path(work, "state/training.db"));
        workspace ws(wsroot, install, j, 64 << 20);
        const std::string session = new_identifier();
        const std::string data_key = random_bytes(32), journal_key = random_bytes(32);
        effective_policy policy = intersect(local_policy(), master_rules());
        policy.max_age_days = 3650;
        policy.pseudonymize = true;
        inventory_scope scope;
        scope.roots = {root};
        const corpus_builder::reader read = [&](const file_facts& file) {
            std::string bytes;
            read_file(file.path, bytes);
            return extract_text(bytes, family_of(file.path));
        };

        corpus_builder b(j, ws, session, data_key, journal_key, policy);
        fictive_pseudonymizer p(corpora, j, session, fictive_settings_for(policy, "en"), nullptr, 8192);
        check(p.writer().empty(), "no corpus before the first text");
        corpus_builder::counts n = b.update(scope, now_unix(), read, p.function(), p.writer());
        const std::string first = p.writer();
        std::string all = corpus_text(data_key, session, b, ws);
        bool hashed = !f.documents.empty();
        for (const auto& d : f.documents) hashed = hashed && d.size() == 64 && d.find('/') == std::string::npos;
        check(n.used == 3 && f.names.size() == 1 && first.size() == 10 + 32 &&
            all.find("Jean Dupont") == std::string::npos && all.find("Lucien Morel") != std::string::npos,
            "the corpus of the session is written with the fictive values of one corpus of Pseudalis");
        check(hashed && f.documents.size() == 3, "each text names its document by the keyed hash of its path");
        check(f.largest_text <= 8192 && f.texts_written > 3, "a long document goes in pieces");
        check(all.find("Paragraph 299: Lucien Morel reviewed") != std::string::npos &&
            std::count(all.begin(), all.end(), '\n') >= 300, "the pieces of a document join in their order");
        bool written_by = true;
        for (const auto& e : b.entries()) written_by = written_by && e.writer == first;
        check(written_by, "each entry names the corpus that wrote it");

        const size_t before = f.requests;
        n = b.update(scope, now_unix(), read, p.function(), p.writer());
        check(n.unchanged == 3 && f.requests == before, "an inventory without change sends nothing to Pseudalis");

        // Pseudalis forgets the corpus (reinstalled, its key gone): a new one, and the documents read again.
        f.forgotten.insert(first.substr(10));
        write_bytes(join_path(root, "d.txt"), "Jean Dupont added a page. " + std::string(body));
        n = b.update(scope, now_unix(), read, p.function(), p.writer());
        const std::string second = p.writer();
        check(n.added == 1 && second != first && !second.empty() && f.names.size() == 2,
            "a corpus Pseudalis no longer knows is made again");
        n = b.update(scope, now_unix(), read, p.function(), p.writer());
        all = corpus_text(data_key, session, b, ws);
        check(n.added == 3 && n.used == 4 && all.find("Lucien Morel") == std::string::npos &&
            all.find("Paul Girard") != std::string::npos,
            "the documents of the former corpus are read again: one value keeps one fictive value");
        size_t pending = 0;
        for (const auto& i : j.pending()) pending += i.kind == "forget_corpus" ? 1 : 0;
        check(pending == 1, "the former corpus waits for its deletion in the journal");
        check(replay_corpus_deletions(j, corpora) == 0, "the deletion of the former corpus is taken up");

        // A Pseudalis that is gone: the documents wait, nothing kept in clear.
        const std::string s2 = new_identifier();
        corpus_builder b2(j, ws, s2, data_key, journal_key, policy);
        fictive_pseudonymizer p2(corpora, j, s2, fictive_settings_for(policy, "en"));
        p2.set_pause_seconds(0);    // the pause after a failure has its own test
        pseudalis_corpora::endpoint_for_tests("http://127.0.0.1:9", token);
        n = b2.update(scope, now_unix(), read, p2.function(), p2.writer());
        check(n.used == 0 && n.reasons["pseudonymization"] == 4 && p2.last_code() == "failed",
            "without Pseudalis the documents are set aside");
        {
            fake_pseudalis old(false);
            pseudalis_corpora::endpoint_for_tests(old.origin(), token);
            n = b2.update(scope, now_unix(), read, p2.function(), p2.writer());
            check(n.used == 0 && p2.last_code() == "outdated", "with a Pseudalis without corpora the documents wait");
        }
        pseudalis_corpora::endpoint_for_tests(f.origin(), token);
        n = b2.update(scope, now_unix(), read, p2.function(), p2.writer());
        check(n.used == 4 && p2.last_code().empty(), "the documents enter once Pseudalis writes fictive values");

        // During the pause after a failure, the documents to pseudonymize wait unread.
        {
            const std::string s3 = new_identifier();
            corpus_builder b3(j, ws, s3, data_key, journal_key, policy);
            fictive_pseudonymizer p3(corpora, j, s3, fictive_settings_for(policy, "en"));
            size_t reads = 0;
            const corpus_builder::reader counting = [&](const file_facts& file) {
                ++reads;
                return read(file);
            };
            pseudalis_corpora::endpoint_for_tests("http://127.0.0.1:9", token);
            n = b3.update(scope, now_unix(), counting, p3.function(), p3.writer(), p3.readiness());
            check(n.used == 0 && reads == 1 && !p3.ready() && n.reasons["pseudonymization"] == 4,
                "after a failure of Pseudalis the documents that follow are set aside unread");
            pseudalis_corpora::endpoint_for_tests(f.origin(), token);
            reads = 0;
            n = b3.update(scope, now_unix(), counting, p3.function(), p3.writer(), p3.readiness());
            check(n.used == 0 && reads == 0 && n.reasons["pseudonymization"] == 4,
                "an inventory during the pause reads nothing to pseudonymize");
            p3.set_pause_seconds(0);
            n = b3.update(scope, now_unix(), counting, p3.function(), p3.writer(), p3.readiness());
            check(n.used == 4 && reads == 4, "the documents set aside are read once the pause ends");
            check(forget_corpus(j, corpora, s3), "the corpus of that session is deleted");
            ws.purge(s3);
            j.erase_documents(s3);
        }

        // The purge: the corpus deleted, or kept in the journal while Pseudalis refuses.
        f.refuse_deletion = true;
        check(!forget_corpus(j, corpora, s2), "a deletion Pseudalis refuses waits");
        check(p2.writer().empty(), "a session being purged names no corpus any more");
        f.refuse_deletion = false;
        const std::string third = f.deletions.back();
        check(replay_corpus_deletions(j, corpora) == 0 && f.deleted.count(third),
            "the deletion is taken up once Pseudalis accepts it");
        check(forget_corpus(j, corpora, session) && f.deleted.count(second.substr(10)), "the purge deletes the corpus");
        check(forget_corpus(j, corpora, session), "a session without corpus has nothing to delete");
        for (const auto& s : {session, s2})
        {
            ws.purge(s);
            j.erase_documents(s);
        }
        check(ws.used() == 0, "the purge erases the corpus");
        check(!f.bad_headers, "every request names its caller");
        pseudalis_corpora::endpoint_for_tests(std::string(), std::string());
    }

    void test_intents(const std::string& work)
    {
        fake_pseudalis f;
        pseudalis_corpora::endpoint_for_tests(f.origin(), token);
        pseudalis_corpora corpora(1);
        journal j(join_path(work, "intents.db"));
        fictive_settings s;
        s.languages = {"en"};
        const auto pending = [&j](const std::string& kind) {
            size_t n = 0;
            for (const auto& i : j.pending()) n += i.kind == kind ? 1 : 0;
            return n;
        };

        const std::string session = new_identifier();
        fictive_pseudonymizer p(corpora, j, session, s);
        std::string text = "Jean Dupont signs.", writer;
        check(p.function()(text, "d1", writer) && text == "Lucien Morel signs." && pending("create_corpus") == 0,
            "the creation of a corpus ends its intent once the journal names the corpus");

        // A creation whose answer was lost: Pseudalis holds a corpus that the journal names nowhere.
        j.begin("create_corpus", new_identifier(), json::object());
        std::string orphan;
        check(corpora.create(s, orphan).ok, "a corpus is made without the journal hearing of it");
        const std::string foreign = random_hex(32);
        {
            std::lock_guard<std::mutex> lock(f.m);
            f.names[foreign] = "Louis Roux";
            f.callers[foreign] = "another-caller";
        }
        check(replay_corpus_deletions(j, corpora) == 1 && !f.deleted.count(orphan),
            "a recent creation waits before the reconciliation");
        f.refuse_list = true;
        check(replay_corpus_deletions(j, corpora, nullptr, 0) == 1 && !f.deleted.count(orphan),
            "without the list of Pseudalis the creation waits");
        f.refuse_list = false;
        const std::string named = p.writer().substr(10);
        check(replay_corpus_deletions(j, corpora, nullptr, 0) == 0 && f.deleted.count(orphan) &&
            !f.deleted.count(named) && !f.deleted.count(foreign) && pending("create_corpus") == 0,
            "the reconciliation deletes the corpus that the journal names nowhere, and it alone");

        // A refusal that Pseudalis answered, or a request that never reached it, made nothing.
        {
            fake_pseudalis old(false);
            pseudalis_corpora::endpoint_for_tests(old.origin(), token);
            fictive_pseudonymizer q(corpora, j, new_identifier(), s);
            text = "Jean Dupont signs.";
            check(!q.function()(text, "d1", writer) && q.last_code() == "outdated" && pending("create_corpus") == 0,
                "a creation that Pseudalis refuses ends its intent");
        }
        pseudalis_corpora::endpoint_for_tests("http://127.0.0.1:9", token);
        {
            fictive_pseudonymizer q(corpora, j, new_identifier(), s);
            text = "Jean Dupont signs.";
            check(!q.function()(text, "d1", writer) && q.last_code() == "failed" && pending("create_corpus") == 0,
                "a creation that never reached Pseudalis ends its intent");
        }
        pseudalis_corpora::endpoint_for_tests(f.origin(), token);

        // After a failure, the documents that follow wait for the end of the pause, without a request.
        f.busy = 100;
        text = "Jean Dupont again.";
        check(!p.function()(text, "d2", writer) && p.last_code() == "busy" && text == "Jean Dupont again.",
            "a Pseudalis busy beyond the wait sets the document aside");
        const size_t before = f.requests;
        f.busy = 0;
        check(!p.function()(text, "d3", writer) && f.requests == before && text == "Jean Dupont again.",
            "the documents that follow are set aside at once while the pause lasts");
        p.set_pause_seconds(0);
        check(p.function()(text, "d3", writer) && text == "Lucien Morel again.", "the documents enter after the pause");

        // A purged session makes no corpus any more, until the student joins it again.
        check(forget_corpus(j, corpora, session) && f.deleted.count(named) && p.writer().empty(),
            "the purge deletes the corpus of the session");
        const size_t made = f.settings.size();
        text = "Jean Dupont again.";
        check(!p.function()(text, "d4", writer) && p.last_code() == "purged" && f.settings.size() == made &&
            text == "Jean Dupont again.", "a pseudonymizer of a purged session makes no corpus");
        allow_corpus(j, session);
        check(p.function()(text, "d4", writer) && f.settings.size() == made + 1 &&
            text.find("Jean Dupont") == std::string::npos, "a session joined again makes its corpus again");
        check(forget_corpus(j, corpora, session) && replay_corpus_deletions(j, corpora, nullptr, 0) == 0,
            "nothing waits once the session is purged");

        // A purge during the creation of the corpus: the corpus made then goes to its deletion.
        {
            const std::string racing = new_identifier();
            fictive_pseudonymizer q(corpora, j, racing, s);
            f.create_delay_ms = 1500;
            const size_t before_race = f.settings.size();
            bool written = true;
            std::string raced = "Jean Dupont races.", raced_writer;
            const int begun = f.creations_begun.load();
            std::thread first([&] { written = q.function()(raced, "d5", raced_writer); });
            for (int k = 0; k < 500 && f.creations_begun.load() == begun; ++k)
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            const bool forgotten_early = forget_corpus(j, corpora, racing);
            first.join();
            f.create_delay_ms = 0;
            std::string survivor;
            {
                std::lock_guard<std::mutex> lock(f.m);
                if (f.settings.size() == before_race + 1)
                    for (const auto& n : f.names)
                        if (!f.deleted.count(n.first) && f.callers[n.first] == "albireo-training") survivor = n.first;
            }
            check(!forgotten_early && !written && q.last_code() == "purged" && raced == "Jean Dupont races." &&
                q.writer().empty() && survivor.empty(),
                "a purge during the creation of a corpus deletes the corpus made, and reports it until then");
            check(forget_corpus(j, corpora, racing) && replay_corpus_deletions(j, corpora, nullptr, 0) == 0,
                "the purge is done once the creation ends");
        }
        check(!f.bad_headers, "every request names its caller");
        pseudalis_corpora::endpoint_for_tests(std::string(), std::string());
    }

    void test_installed(const std::string& scratch)
    {
        pseudalis_corpora c(120);
        const json st = c.status();
        check(st["found"].as_bool(), "Pseudalis is found: " + st["reason"].str());
        if (!st["found"].as_bool()) return;
        fictive_settings s;
        s.languages = {"fr", "en"};
        std::string a, b;
        check(c.create(s, a).ok && c.create(s, b).ok && a != b, "two corpora are made");
        const std::string original =
            "Jean Dupont habite 12 rue des Lilas, 35000 Rennes.\n"
            "Son adresse est jean.dupont@acme.fr et son num\xC3\xA9ro le 06 12 34 56 78.\n"
            "Il a rencontr\xC3\xA9 Marie Durand le 3 mars 2025 \xC3\xA0 Lyon.\n";
        std::vector<pseudalis_corpora::text> t(1);
        t[0].ref = "1";
        t[0].text = original;
        t[0].document = "doc";
        pseudalis_corpora::result r = c.write(a, t);
        const std::string once = t[0].text;
        check(r.ok && once != original && once.find("Dupont") == std::string::npos &&
            once.find("jean.dupont@acme.fr") == std::string::npos && once.find("06 12 34 56 78") == std::string::npos,
            "a text is written without its personal values: " + once);
        check(std::count(once.begin(), once.end(), '\n') == 3, "the lines of the text are kept");
        t[0].text = original;
        r = c.write(a, t);
        check(r.ok && t[0].text == once, "the same text in the same corpus gives the same values");
        t[0].text = original;
        r = c.write(b, t);
        check(r.ok && t[0].text != once, "another corpus gives other values");

        // The pseudonymizer of a session, with a text cut in pieces.
        const std::string work = join_path(scratch, "installed");
        make_dirs(work);
        {
            journal j(join_path(work, "training.db"));
            const std::string session = new_identifier();
            fictive_pseudonymizer p(c, j, session, s, nullptr, 4096);
            std::string text;
            for (int k = 0; k < 40; ++k) text += original;
            const auto lines = std::count(text.begin(), text.end(), '\n');
            std::string writer;
            const bool ok = p.function()(text, "a document", writer);
            check(ok && writer == p.writer() && std::count(text.begin(), text.end(), '\n') == lines &&
                text.find("Dupont") == std::string::npos, "a text cut in pieces keeps its lines and loses its values");
            check(forget_corpus(j, c, session), "the corpus of the session is deleted");
        }
        remove_tree(work);
        check(c.remove(a).ok && c.remove(b).ok, "the corpora are deleted");
        t[0].text = original;
        r = c.write(a, t);
        check(!r.ok && r.code == "deleted" && t[0].text == original, "a deleted corpus writes nothing");
    }
}

int main(int argc, char** argv)
{
    if (argc < 2)
    {
        std::printf("usage: test_pseudalis <scratch folder> [--installed]\n");
        return 2;
    }
    const std::string work = join_path(argv[1], "test_pseudalis-" + random_hex(8));
    make_dirs(work);
    try
    {
        if (argc > 2 && std::string(argv[2]) == "--installed")
        {
            test_installed(work);
        }
        else
        {
            test_settings_and_pieces();
            test_client();
            test_corpus(work);
            test_intents(work);
        }
    }
    catch (const std::exception& e)
    {
        check(false, std::string("unexpected exception: ") + e.what());
    }
    remove_tree(work);
    std::printf("%s: %d failure(s)\n", failures ? "FAILED" : "PASSED", failures);
    return failures ? 1 : 0;
}
