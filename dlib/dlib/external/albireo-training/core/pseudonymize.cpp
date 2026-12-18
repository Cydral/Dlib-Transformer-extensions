// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#if defined(_WIN32) && !defined(_WIN32_WINNT)
#define _WIN32_WINNT 0x0A00
#endif
#include <dlib/external/httplib/httplib.h>

#include "pseudonymize.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#endif

#include "../../albireo/common/platform.h"
#include "../../albireo/host/certificates.h"
#include "../../albireo/host/http_fetch.h"
#include "schema.h"

namespace albireo
{
namespace training
{
    namespace
    {
        std::mutex test_m;
        std::string test_origin, test_token;

        // The languages Pseudalis writes fictive values in.
        const char* const fictive_languages[] = {"fr", "en", "de", "es", "it"};

        bool fictive_language(const std::string& l)
        {
            for (const char* f : fictive_languages)
                if (l == f) return true;
            return false;
        }

        // Thrown from the socket of a client about to connect once its request is cancelled.
        struct request_cancelled
        {
        };

        bool hex_id(const std::string& id)
        {
            if (id.size() != 32) return false;
            for (char c : id)
                if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
            return true;
        }

        std::string trim_token(const std::string& s)
        {
            size_t b = 0, e = s.size();
            while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) ++b;
            while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' || s[e - 1] == '\n')) --e;
            return s.substr(b, e - b);
        }

        // The administration token: printable ASCII, 32 characters at least, 4096 at most.
        bool valid_token(const std::string& t)
        {
            if (t.size() < 32 || t.size() > 4096) return false;
            for (char c : t)
                if (static_cast<unsigned char>(c) <= 32 || static_cast<unsigned char>(c) > 126) return false;
            return true;
        }

        // The code a refusal of Pseudalis names, from its status and the code of its error ({"error", "code"}).
        std::string refusal_code(int status, const json& answer)
        {
            const std::string code = answer["code"].str();
            if (status == 404 && code == "corpus_unknown") return "unknown";
            // A route the server does not have: a version of Pseudalis before the corpora.
            if (status == 404 || status == 405) return "outdated";
            if (status == 410 || code == "corpus_deleted") return "deleted";
            if (status == 403 && code == "corpus_caller") return "caller";
            if (status == 400 || status == 413 || status == 422) return "refused";
            return "failed";
        }

        const char* const corpus_name_prefix = "pseudalis.corpus.";
        const char* const purged_prefix = "pseudalis.purged.";
        const char* const writer_prefix = "pseudalis:";

        /*
            Deletes the corpus of a pending intent, and marks the intent done once the corpus is gone,
            or belongs to another Windows account, which alone could delete it: no later attempt would
            succeed.
        */
        bool take_up_deletion(journal& j, pseudalis_corpora& corpora, const intent& i, cancellable* cancel)
        {
            const std::string corpus = i.payload["corpus"].str();
            if (hex_id(corpus))
            {
                const pseudalis_corpora::result r = corpora.remove(corpus, cancel);
                if (!r.ok && r.code != "caller") return false;
            }
            j.finish(i.id);
            return true;
        }
    }

    json fictive_settings::to_json() const
    {
        json j = json::object();
        json l = json::array();
        for (const auto& s : languages) l.push_back(s);
        j["languages"] = l;
        j["date_shift_days"] = date_shift_days;
        j["keep_city"] = keep_city;
        // No sentence of articles 9 and 10 of the GDPR is told apart by Pseudalis 1.1.0: generalize, the
        // default, leaves every text in the corpus.
        j["sensitive_sentences"] = "generalize";
        return j;
    }

    fictive_settings fictive_settings_for(const effective_policy& policy, const std::string& primary)
    {
        fictive_settings s;
        std::vector<std::string> allowed;
        if (policy.languages.empty())
            for (const char* f : fictive_languages) allowed.push_back(f);
        else
            for (const auto& l : policy.languages)
                if (fictive_language(l)) allowed.push_back(l);
        if (std::find(allowed.begin(), allowed.end(), primary) != allowed.end())
            s.languages.push_back(primary);
        for (const auto& l : allowed)
            if (std::find(s.languages.begin(), s.languages.end(), l) == s.languages.end()) s.languages.push_back(l);
        if (s.languages.empty()) s.languages.push_back("en");
        s.date_shift_days = std::max(7LL, std::min(3650LL, policy.date_shift_days));
        s.keep_city = policy.keep_cities;
        return s;
    }

    std::string computer_language()
    {
        std::string name;
#if defined(_WIN32)
        wchar_t buf[LOCALE_NAME_MAX_LENGTH] = {};
        if (GetSystemDefaultLocaleName(buf, LOCALE_NAME_MAX_LENGTH) > 0)
            for (const wchar_t* p = buf; *p && name.size() < 16; ++p) name.push_back(static_cast<char>(*p & 0x7f));
#else
        for (const char* var : {"LC_ALL", "LC_MESSAGES", "LANG"})
        {
            const char* v = std::getenv(var);
            if (v && *v)
            {
                name = v;
                break;
            }
        }
#endif
        std::string code;
        for (char c : name)
        {
            if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
            if (c < 'a' || c > 'z') break;
            code.push_back(c);
        }
        return code.size() == 2 ? code : std::string();
    }

    pseudalis_corpora::pseudalis_corpora(int busy_wait_seconds) :
        busy_wait_seconds_(std::max(0, busy_wait_seconds))
    {
    }

    void pseudalis_corpora::endpoint_for_tests(const std::string& origin, const std::string& token)
    {
        std::lock_guard<std::mutex> lock(test_m);
        test_origin = origin;
        test_token = token;
    }

    bool pseudalis_corpora::locate(endpoint& e, std::string& code, std::string& error)
    {
        {
            std::lock_guard<std::mutex> lock(test_m);
            if (!test_origin.empty())
            {
                e.origin = test_origin;
                e.ca.clear();
                e.token_path.clear();
                return true;
            }
        }
        const std::string dir = pseudalis_client::pseudalis_data_dir();
        if (dir.empty())
        {
            code = "not_installed";
            error = "Pseudalis is not installed";
            return false;
        }
        e.ca = join_path(join_path(dir, "certificates"), "pseudalis-authority.crt");
        if (!file_exists(e.ca))
        {
            code = "no_authority";
            error = "the local authority of Pseudalis is missing";
            return false;
        }
        const std::string settings_path = join_path(dir, "settings.json");
        e.token_path = join_path(dir, "admin.token");
        /*
            A folder, an authority, settings or a token that another account than SYSTEM or the
            administrators could have written are not those of Pseudalis: the texts would reach
            whoever placed them, and the token would open the corpora to them.
        */
        if (!folder_admin_only(dir) || !folder_admin_only(join_path(dir, "certificates")) || !owned_by_system(e.ca) ||
            (file_exists(settings_path) && !owned_by_system(settings_path)))
        {
            code = "unprotected";
            error = "the data folder of Pseudalis is not protected";
            return false;
        }
        if (!file_exists(e.token_path) || !owned_by_system(e.token_path))
        {
            code = "no_token";
            error = "the administration token of Pseudalis is missing or not protected";
            return false;
        }
        int port = 8444;
        std::string text;
        json settings;
        if (read_file(settings_path, text, 1u << 20) && json::parse(text, settings))
        {
            const long long p = settings["port"].as_int(8444);
            port = p >= 1 && p <= 65535 ? static_cast<int>(p) : 8444;
        }
        e.origin = "https://localhost:" + std::to_string(port);
        return true;
    }

    json pseudalis_corpora::status()
    {
        endpoint e;
        std::string code, error;
        json j = json::object();
        const bool found = locate(e, code, error);
        j["found"] = found;
        j["code"] = found ? std::string() : code;
        j["reason"] = found ? std::string() : error;
        return j;
    }

    pseudalis_corpora::result pseudalis_corpora::send(const std::string& method, const std::string& path,
        const json* body, cancellable* cancel, json& answer)
    {
        result r;
        endpoint e;
        if (!locate(e, r.code, r.error)) return r;
        // The body holds texts of documents: it leaves memory overwritten, whatever the way out.
        std::string payload = body ? body->dump() : std::string();
        struct wipe_on_exit
        {
            std::string& s;
            ~wipe_on_exit() { wipe_secret(s); }
        } payload_wiper{payload};
        const auto start = std::chrono::steady_clock::now();
        for (;;)
        {
            r.status = 0;
            r.sent = false;
            std::string token;
            if (e.token_path.empty())
            {
                std::lock_guard<std::mutex> lock(test_m);
                token = test_token;
            }
            else
            {
                std::string raw;
                if (read_file(e.token_path, raw, 8192)) token = trim_token(raw);
                wipe_secret(raw);
            }
            if (!valid_token(token))
            {
                wipe_secret(token);
                r.code = "no_token";
                r.error = "the administration token of Pseudalis cannot be read";
                return r;
            }
            const auto c = std::make_shared<httplib::Client>(e.origin);
            if (!e.ca.empty())
            {
                // The certificate names localhost, reached on 127.0.0.1 alone, where no other account listens.
                c->set_hostname_addr_map({{"localhost", "127.0.0.1"}});
                c->enable_system_ca(false);
                c->set_ca_cert_path(e.ca);
                c->enable_server_certificate_verification(true);
            }
            c->set_connection_timeout(3);
            // The detection of a piece of text takes its time on the processor.
            c->set_read_timeout(300);
            c->set_write_timeout(60);
            c->set_keep_alive(false);
            c->set_socket_options([cancel](socket_t sock) {
                if (!(cancel && cancel->cancelled())) return;
                httplib::detail::close_socket(sock);
                throw request_cancelled();
            });
            httplib::Headers headers = {{"X-Pseudalis-Admin", token}, {"X-Pseudalis-Caller", "albireo-training"}};
            wipe_secret(token);
            http_registration registered(c);
            if (cancel) cancel->hold(c);
            httplib::Result h;
            bool thrown = false;
            if (!(cancel && cancel->cancelled()))
            {
                r.sent = true;
                try
                {
                    if (method == "POST")
                        h = c->Post(path, headers, payload, "application/json");
                    else if (method == "DELETE")
                        h = c->Delete(path, headers);
                    else
                        h = c->Get(path, headers);
                }
                catch (...)
                {
                    thrown = true;
                }
            }
            for (auto& kv : headers) wipe_secret(kv.second);
            if (cancel) cancel->release();
            if (thrown || (cancel && cancel->cancelled()) || http_cancelled())
            {
                r.code = "cancelled";
                r.error = "the request to Pseudalis was cancelled";
                return r;
            }
            if (!h)
            {
                // A connection refused carried nothing to Pseudalis.
                r.sent = h.error() != httplib::Error::Connection;
                r.code = "failed";
                r.error = "Pseudalis does not answer: " + httplib::to_string(h.error());
                return r;
            }
            r.status = h->status;
            answer = json::parse_or_null(h->body);
            if (h->status >= 200 && h->status < 300 && answer.is_object())
            {
                r.ok = true;
                return r;
            }
            /*
                Pseudalis busy with files answers 503 for a while: the request waits for it, at the
                pace it gives (Retry-After, 1 to 30 seconds), until busy_wait_seconds.
            */
            if (h->status == 503)
            {
                long long pause = std::atoll(h->get_header_value("Retry-After").c_str());
                pause = std::max(1LL, std::min(30LL, pause > 0 ? pause : 5));
                const auto waited = std::chrono::steady_clock::now() - start;
                if (waited + std::chrono::seconds(pause) <= std::chrono::seconds(busy_wait_seconds_))
                {
                    for (long long k = 0; k < pause * 10; ++k)
                    {
                        if ((cancel && cancel->cancelled()) || http_cancelled())
                        {
                            r.code = "cancelled";
                            r.error = "the request to Pseudalis was cancelled";
                            return r;
                        }
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    }
                    continue;
                }
                r.code = "busy";
                r.error = "Pseudalis is busy with other files";
                return r;
            }
            if (h->status == 401)
            {
                r.code = "no_token";
                r.error = "Pseudalis refuses its administration token";
                return r;
            }
            r.code = refusal_code(h->status, answer);
            r.error = "Pseudalis refused the request (" + std::to_string(h->status) + " " + answer["code"].str() + ")";
            return r;
        }
    }

    pseudalis_corpora::result pseudalis_corpora::create(const fictive_settings& settings, std::string& id,
        cancellable* cancel)
    {
        json answer;
        const json body = settings.to_json();
        result r = send("POST", "/v1/corpus", &body, cancel, answer);
        if (!r.ok) return r;
        const std::string made = answer["corpus_id"].str();
        if (!hex_id(made))
        {
            r.ok = false;
            r.code = "failed";
            r.error = "Pseudalis gave no valid corpus identifier";
            return r;
        }
        id = made;
        return r;
    }

    pseudalis_corpora::result pseudalis_corpora::write(const std::string& id, std::vector<text>& texts,
        cancellable* cancel)
    {
        result r;
        size_t bytes = 0;
        for (const auto& t : texts) bytes += t.text.size();
        if (!hex_id(id) || texts.empty() || texts.size() > 256 || bytes > (size_t(4) << 20))
        {
            r.code = "refused";
            r.error = "a batch holds 1 to 256 texts and 4 MiB at most";
            return r;
        }
        json list = json::array();
        for (const auto& t : texts)
        {
            json one = json::object();
            one["ref"] = t.ref;
            one["text"] = t.text;
            one["document"] = t.document;
            list.push_back(std::move(one));
        }
        json body = json::object();
        body["substitutes"] = "fictive";
        body["texts"] = std::move(list);
        json answer;
        r = send("POST", "/v1/corpus/" + id + "/texts", &body, cancel, answer);
        // The texts of the request leave memory overwritten.
        json& sent = body["texts"];
        for (size_t k = 0; k < sent.size(); ++k) wipe_secret(const_cast<std::string&>(sent.at(k)["text"].as_string()));
        body = json();
        if (!r.ok) return r;
        // The results come back in the order of the texts, each with its reference.
        const json& results = answer["results"];
        bool valid = results.is_array() && results.size() == texts.size();
        for (size_t k = 0; valid && k < texts.size(); ++k)
            valid = results[k]["ref"].str() == texts[k].ref && results[k]["text"].is_string() &&
                !results[k]["dropped"].as_bool(false);
        if (!valid)
        {
            r.ok = false;
            r.code = "failed";
            r.error = "the results of Pseudalis do not match the texts";
            return r;
        }
        /*
            Each result is a text, as a document of the corpus (utf8_text(), 0.19.0): a result that holds a NUL
            character or bytes outside UTF-8 is taken in its text form, each of them written U+FFFD (text_form()),
            so that the document and those after it go on.
        */
        for (size_t k = 0; k < texts.size(); ++k)
        {
            wipe_secret(texts[k].text);
            const std::string& written = results[k]["text"].as_string();
            texts[k].text = utf8_text(written) ? written : text_form(written);
        }
        return r;
    }

    pseudalis_corpora::result pseudalis_corpora::remove(const std::string& id, cancellable* cancel)
    {
        result r;
        if (!hex_id(id))
        {
            r.code = "refused";
            r.error = "not an identifier of a corpus";
            return r;
        }
        json answer;
        r = send("DELETE", "/v1/corpus/" + id, nullptr, cancel, answer);
        if (!r.ok && r.code == "unknown")
        {
            r.ok = true;
            r.code.clear();
            r.error.clear();
        }
        return r;
    }

    pseudalis_corpora::result pseudalis_corpora::list(std::vector<corpus_entry>& corpora, cancellable* cancel)
    {
        json answer;
        result r = send("GET", "/v1/corpora", nullptr, cancel, answer);
        if (!r.ok) return r;
        const json& list = answer["corpora"];
        if (!list.is_array())
        {
            r.ok = false;
            r.code = "failed";
            r.error = "Pseudalis gave no list of corpora";
            return r;
        }
        corpora.clear();
        for (size_t k = 0; k < list.size(); ++k)
        {
            corpus_entry e;
            e.id = list[k]["corpus_id"].str();
            e.caller = list[k]["caller"].str();
            e.deleted = !list[k]["deleted"].str().empty();
            if (hex_id(e.id)) corpora.push_back(e);
        }
        return r;
    }

    fictive_pseudonymizer::fictive_pseudonymizer(pseudalis_corpora& corpora, journal& j, const std::string& session,
        const fictive_settings& settings, cancellable* cancel, size_t piece_bytes) :
        corpora_(corpora), j_(j), session_(session), settings_(settings), cancel_(cancel),
        piece_bytes_(std::max(size_t(4096), std::min(piece_bytes, size_t(512) << 10)))
    {
    }

    corpus_builder::pseudonymizer fictive_pseudonymizer::function()
    {
        return [this](std::string& text, const std::string& document, std::string& writer) {
            return pseudonymize(text, document, writer);
        };
    }

    corpus_builder::readiness fictive_pseudonymizer::readiness()
    {
        return [this]() { return ready(); };
    }

    std::string fictive_pseudonymizer::writer()
    {
        std::string id;
        return j_.get(corpus_name_prefix + session_, id) && hex_id(id) ? writer_prefix + id : std::string();
    }

    namespace
    {
        bool lower_letter(char c)
        {
            return c >= 'a' && c <= 'z';
        }

        bool upper_letter(char c)
        {
            return c >= 'A' && c <= 'Z';
        }

        bool digit(char c)
        {
            return c >= '0' && c <= '9';
        }

        bool blank(char c)
        {
            return c == ' ' || c == '\t' || c == '\r';
        }

        // The last character of the line that ends at the line feed p, blanks aside; npos for an empty line.
        size_t line_last(const std::string& text, size_t from, size_t p)
        {
            while (p > from && blank(text[p - 1])) --p;
            return p > from ? p - 1 : std::string::npos;
        }

        // The first character of the line that starts after the line feed p, blanks aside; npos for an empty line.
        size_t line_first(const std::string& text, size_t p)
        {
            ++p;
            while (p < text.size() && blank(text[p])) ++p;
            return p < text.size() && text[p] != '\n' ? p : std::string::npos;
        }

        /*
            Whether the line that ends at the line feed p ends with an initial or a civility (J., M., Mme,
            Dr, Herr...), which the name on the next line follows.
        */
        bool ends_with_title(const std::string& text, size_t from, size_t p)
        {
            const size_t last = line_last(text, from, p);
            if (last == std::string::npos) return false;
            size_t end = last + 1;
            if (text[last] == '.') --end;
            size_t start = end;
            while (start > from && (upper_letter(text[start - 1]) || lower_letter(text[start - 1]))) --start;
            if (start == end || (start > from && !blank(text[start - 1]) && text[start - 1] != '\n' &&
                    text[start - 1] != '(' && text[start - 1] != ','))
                return false;
            const std::string word = text.substr(start, end - start);
            if (word.size() == 1) return upper_letter(word[0]);
            static const char* const titles[] = {"M", "Mme", "Mlle", "Mmes", "MM", "Me", "Dr", "Pr", "Prof", "Mr",
                                                 "Mrs", "Ms", "Sr", "Sra", "Srta", "Hr", "Fr", "Herr", "Frau",
                                                 "Sig", "Sigra", "Dott", "Avv", "Ing", "St"};
            for (const char* t : titles)
                if (word == t) return true;
            return false;
        }

        // Whether the line that ends at the line feed p ends with the abbreviation of a street (av., bd, Str.,
        // Hauptstr.), which the rest of an address follows.
        bool ends_with_street(const std::string& text, size_t from, size_t p)
        {
            const size_t last = line_last(text, from, p);
            if (last == std::string::npos || text[last] != '.') return false;
            size_t start = last;
            while (start > from && (upper_letter(text[start - 1]) || lower_letter(text[start - 1]))) --start;
            std::string word = text.substr(start, last - start);
            for (char& c : word) c = static_cast<char>(c >= 'A' && c <= 'Z' ? c - 'A' + 'a' : c);
            static const char* const streets[] = {"av", "ave", "bd", "blvd", "rd", "pl", "ch", "imp", "sq", "pza",
                                                  "str", "ste", "rte", "fbg", "qu", "crs", "chem", "all", "vle"};
            for (const char* t : streets)
                if (word == t) return true;
            return word.size() > 3 && word.compare(word.size() - 3, 3, "str") == 0;
        }

        /*
            Whether the line that ends at the line feed p ends with a particle of a name or a word of an
            address (de, des, van, rue, via, calle...), which the rest of the name or of the address follows.
        */
        bool ends_with_particle(const std::string& text, size_t from, size_t p)
        {
            const size_t last = line_last(text, from, p);
            if (last == std::string::npos || !lower_letter(text[last])) return false;
            size_t start = last + 1;
            while (start > from && lower_letter(text[start - 1])) --start;
            if (start > from && upper_letter(text[start - 1])) return false;
            const std::string word = text.substr(start, last + 1 - start);
            static const char* const particles[] = {"de", "des", "du", "la", "le", "les", "von", "van", "der", "den",
                                                    "zu", "di", "del", "della", "da", "dos", "das", "do", "y", "el",
                                                    "al", "rue", "avenue", "boulevard", "chemin", "impasse", "place",
                                                    "quai", "route", "via", "viale", "piazza", "calle", "plaza",
                                                    "paseo", "avenida", "strasse", "weg", "platz", "gasse"};
            for (const char* t : particles)
                if (word == t) return true;
            return false;
        }

        /*
            Whether a value may go on from the line that ends at the line feed p to the next one: a number
            (digits on both sides), a name in capitals, a name after an initial, a civility or a particle,
            an address after the abbreviation of a street or a word of an address. A line that ends with
            a capitalized word before one that begins with another is taken for two records (a city, a
            company): a document whose lines hold no sentence is a list.
        */
        bool continues(const std::string& text, size_t from, size_t p)
        {
            if (ends_with_title(text, from, p) || ends_with_street(text, from, p) || ends_with_particle(text, from, p))
                return true;
            const size_t last = line_last(text, from, p);
            const size_t first = line_first(text, p);
            if (last == std::string::npos || first == std::string::npos) return false;
            if (digit(text[last]) && digit(text[first])) return true;
            return upper_letter(text[last]) && last > from && upper_letter(text[last - 1]) &&
                upper_letter(text[first]) && first + 1 < text.size() && upper_letter(text[first + 1]);
        }

        // Whether the line that ends at the line feed p holds a tab, a semicolon or a bar: a record of a table.
        bool record(const std::string& text, size_t from, size_t p)
        {
            size_t start = p;
            while (start > from && text[start - 1] != '\n') --start;
            for (size_t q = start; q < p; ++q)
                if (text[q] == '\t' || text[q] == ';' || text[q] == '|') return true;
            return false;
        }

        /*
            The places where a text may be cut, from the one that holds no value across it to the last
            resort: a cut falls just after the place.
                1: the end of a paragraph;
                2: the end of a line that closes a sentence or a clause, the next line beginning with no
                   digit, an initial, a civility or the abbreviation of a street aside;
                3: the end of a record of a table, a line that holds a tab, a semicolon or a bar, on which
                   no value goes on to the next line (continues());
                4: the end of a line on which no value goes on to the next line;
                5: the end of any record;
                6: the end of any line;
                7: the end of an element of data on one line, "}," or "]," outside a string (last_cut());
                8: a space between two words of lower case letters, the first of two letters at least;
                9: a space between two characters that are not both digits.
            A line of a table is a record, which no value crosses; a value wraps on two lines in the
            layout of a page (an IBAN, a telephone, a name in capitals, an address), which ranks 2 to 4
            leave.
        */
        bool cut_place(const std::string& text, size_t from, size_t p, int rank)
        {
            if (rank >= 8)
            {
                if (text[p] != ' ' || p + 1 >= text.size() || p < from + 1) return false;
                if (rank == 8)
                    return p >= from + 2 && lower_letter(text[p + 1]) && lower_letter(text[p - 1]) &&
                        lower_letter(text[p - 2]);
                return !(digit(text[p - 1]) && digit(text[p + 1]));
            }
            if (text[p] != '\n') return false;
            switch (rank)
            {
            case 1:
                return p > from && text[p - 1] == '\n';
            case 2:
            {
                const size_t last = line_last(text, from, p);
                const size_t first = line_first(text, p);
                return last != std::string::npos && std::string(".!?;:)]\"'").find(text[last]) != std::string::npos &&
                    !ends_with_title(text, from, p) && !ends_with_street(text, from, p) &&
                    !(first != std::string::npos && digit(text[first]));
            }
            case 3:
                return record(text, from, p) && !continues(text, from, p);
            case 4:
                return !continues(text, from, p);
            case 5:
                return record(text, from, p);
            default:
                return true;
            }
        }

        // The place just after the last cut of the rank in [from, to), npos when the window holds none.
        size_t last_cut(const std::string& text, size_t from, size_t to, int rank)
        {
            to = std::min(to, text.size());
            if (rank == 7)
            {
                // Read forward from the start of the piece, which falls outside a string, to know the strings.
                size_t found = std::string::npos;
                bool quoted = false;
                for (size_t p = from; p < to; ++p)
                {
                    if (quoted)
                    {
                        if (text[p] == '\\') ++p;
                        else if (text[p] == '"') quoted = false;
                        continue;
                    }
                    if (text[p] == '"')
                    {
                        quoted = true;
                    }
                    else if (text[p] == ',' && p + 1 < to)
                    {
                        size_t q = p;
                        while (q > from && blank(text[q - 1])) --q;
                        if (q > from && (text[q - 1] == '}' || text[q - 1] == ']')) found = p + 1;
                    }
                }
                return found;
            }
            for (size_t p = to; p-- > from + 1;)
                if (cut_place(text, from, p, rank)) return p + 1;
            return std::string::npos;
        }
    }

    std::vector<std::string> fictive_pseudonymizer::pieces(const std::string& text, size_t piece_bytes)
    {
        std::vector<std::string> out;
        size_t at = 0;
        for (const size_t end : piece_ends(text, piece_bytes))
        {
            out.push_back(text.substr(at, end - at));
            at = end;
        }
        return out;
    }

    std::vector<size_t> fictive_pseudonymizer::piece_ends(const std::string& text, size_t piece_bytes)
    {
        /*
            Each piece goes alone to Pseudalis, which reads a value cut in two as two values or as none:
            a piece ends at the best line end of cut_place() within the piece, else within four pieces, the
            rest of the text whole when it fits in four pieces; at the end of an element of data on one
            line then, at a space, and at the end of a character only when four pieces hold none of them,
            which no document of words writes.
        */
        std::vector<size_t> out;
        piece_bytes = std::max(piece_bytes, size_t(16));
        const size_t widest = piece_bytes * 4;
        size_t at = 0;
        while (at < text.size())
        {
            size_t end = text.size();
            if (end - at > piece_bytes)
            {
                end = std::string::npos;
                for (int rank = 1; rank <= 6 && end == std::string::npos; ++rank)
                    end = last_cut(text, at, at + piece_bytes, rank);
                for (int rank = 1; rank <= 6 && end == std::string::npos; ++rank)
                    end = text.size() - at <= widest ? text.size() : last_cut(text, at, at + widest, rank);
                for (int rank = 7; rank <= 9 && end == std::string::npos; ++rank)
                {
                    end = last_cut(text, at, at + piece_bytes, rank);
                    if (end == std::string::npos) end = last_cut(text, at, at + widest, rank);
                }
                if (end == std::string::npos)
                {
                    end = at + piece_bytes;
                    while (end > at + 1 && (static_cast<unsigned char>(text[end]) & 0xC0) == 0x80) --end;
                }
            }
            out.push_back(end);
            at = end;
        }
        return out;
    }

    bool fictive_pseudonymizer::corpus(std::string& id, bool again)
    {
        const std::string name = corpus_name_prefix + session_;
        std::string mark;
        if (j_.get(purged_prefix + session_, mark))
        {
            // The session was purged: its corpus is gone and none is made again.
            last_code_ = "purged";
            return false;
        }
        if (!again && j_.get(name, id) && hex_id(id)) return true;
        if (again)
        {
            // The former corpus goes: whatever Pseudalis still holds of it is deleted later.
            j_.transaction([&] {
                std::string former;
                if (j_.get(name, former) && hex_id(former))
                {
                    json payload = json::object();
                    payload["corpus"] = former;
                    j_.begin("forget_corpus", session_, payload);
                }
                j_.erase(name);
            });
        }
        /*
            The creation runs under an intent, done once the journal names the corpus: a corpus that
            Pseudalis made while the request was cut is found by replay_corpus_deletions(). A refusal
            that Pseudalis answered, or a request that never reached it, made nothing, and ends the
            intent at once.
        */
        // The mark of a purge is read again with the beginning of the intent, which a purge then reports.
        long long creating = 0;
        j_.transaction([&] {
            std::string purged;
            if (!j_.get(purged_prefix + session_, purged))
                creating = j_.begin("create_corpus", session_, json::object());
        });
        if (creating == 0)
        {
            last_code_ = "purged";
            return false;
        }
        std::string made;
        const pseudalis_corpora::result r = corpora_.create(settings_, made, cancel_);
        if (!r.ok)
        {
            if (r.status != 0 || !r.sent) j_.finish(creating);
            last_code_ = r.code;
            return false;
        }
        /*
            A purge of the session during the creation leaves its mark, read again with the name: the
            corpus made then goes to its deletion, never into the journal.
        */
        long long forgetting = 0;
        j_.transaction([&] {
            std::string purged;
            if (j_.get(purged_prefix + session_, purged))
            {
                json payload = json::object();
                payload["corpus"] = made;
                forgetting = j_.begin("forget_corpus", session_, payload);
            }
            else
            {
                j_.put(name, made);
            }
            j_.finish(creating);
        });
        if (forgetting != 0)
        {
            for (const intent& i : j_.pending())
                if (i.id == forgetting) take_up_deletion(j_, corpora_, i, cancel_);
            last_code_ = "purged";
            return false;
        }
        id = made;
        return true;
    }

    bool fictive_pseudonymizer::pseudonymize(std::string& text, const std::string& document, std::string& writer)
    {
        // After a failure of Pseudalis, the documents that follow wait for the end of the pause at once.
        if (!ready()) return false;
        paused_ = false;
        const auto fail = [this]() {
            static const char* const lasting[] = {"busy", "failed", "cancelled", "no_token", "outdated",
                                                  "not_installed", "no_authority", "unprotected"};
            for (const char* c : lasting)
                if (last_code_ == c && pause_seconds_ > 0)
                {
                    paused_ = true;
                    paused_until_ = std::chrono::steady_clock::now() + std::chrono::seconds(pause_seconds_);
                }
            return false;
        };
        std::string id;
        if (!corpus(id, false)) return fail();
        // The pieces go one at a time, cut from the text as they leave: the text and what Pseudalis wrote of it
        // stay the only lasting copies of the document, the bodies of the requests overwritten once sent.
        const std::vector<size_t> ends = piece_ends(text, piece_bytes_);
        std::string out;
        out.reserve(text.size() + text.size() / 8);
        bool made_again = false;
        size_t k = 0;
        while (k < ends.size())
        {
            const size_t start = k == 0 ? 0 : ends[k - 1];
            std::vector<pseudalis_corpora::text> batch(1);
            batch[0].ref = std::to_string(k);
            batch[0].text = text.substr(start, ends[k] - start);
            batch[0].document = document;
            const pseudalis_corpora::result r = corpora_.write(id, batch, cancel_);
            if (r.ok)
            {
                out += batch[0].text;
                wipe_secret(batch[0].text);
                ++k;
                continue;
            }
            wipe_secret(batch[0].text);
            if (made_again || (r.code != "unknown" && r.code != "deleted" && r.code != "caller"))
            {
                last_code_ = r.code;
                wipe_secret(out);
                return fail();
            }
            // A corpus Pseudalis no longer knows: a new one, and the pieces written so far again under it.
            made_again = true;
            wipe_secret(out);
            out.clear();
            k = 0;
            if (!corpus(id, true)) return fail();
        }
        wipe_secret(text);
        text.swap(out);
        writer = writer_prefix + id;
        last_code_.clear();
        return true;
    }

    bool forget_corpus(journal& j, pseudalis_corpora& corpora, const std::string& session, cancellable* cancel)
    {
        const std::string name = corpus_name_prefix + session;
        j.transaction([&] {
            // The name is read under the transaction, which a creation that names its corpus waits for.
            std::string id;
            if (j.get(name, id) && hex_id(id))
            {
                json payload = json::object();
                payload["corpus"] = id;
                j.begin("forget_corpus", session, payload);
            }
            j.erase(name);
            // The mark of the purge keeps a pseudonymizer of the session still at work from making a corpus.
            j.put(purged_prefix + session, "1");
        });
        bool done = true;
        for (const intent& i : j.pending())
        {
            if (i.kind == "forget_corpus" && i.session == session && !take_up_deletion(j, corpora, i, cancel))
                done = false;
            // A creation of the session still running, or whose answer was lost, may yet leave a corpus: its end
            // deletes it, or the reconciliation does.
            if (i.kind == "create_corpus" && i.session == session) done = false;
        }
        return done;
    }

    void allow_corpus(journal& j, const std::string& session)
    {
        j.erase(purged_prefix + session);
    }

    size_t replay_corpus_deletions(journal& j, pseudalis_corpora& corpora, cancellable* cancel,
        long long orphan_seconds)
    {
        size_t left = 0, running = 0;
        std::vector<long long> creations;
        const long long now = static_cast<long long>(now_unix());
        for (const intent& i : j.pending())
        {
            if (i.kind == "forget_corpus" && !take_up_deletion(j, corpora, i, cancel)) ++left;
            if (i.kind == "create_corpus")
            {
                if (now - i.created >= orphan_seconds)
                    creations.push_back(i.id);
                else
                    ++running;
            }
        }
        if (creations.empty() || running > 0) return left + creations.size() + running;
        /*
            A creation cut short may have left a corpus that the journal names nowhere: the corpora of
            this caller that no session names and no deletion waits for are deleted. A corpus of the
            caller made by another account is refused to this one and stays with it. The journal is read
            after the list, the intents before the names, and nothing is deleted while a creation runs:
            a corpus the list holds is then named, or waits for its deletion.
        */
        std::vector<pseudalis_corpora::corpus_entry> held;
        if (!corpora.list(held, cancel).ok) return left + creations.size();
        std::vector<std::string> named;
        for (const intent& i : j.pending())
        {
            if (i.kind == "create_corpus" && std::find(creations.begin(), creations.end(), i.id) == creations.end())
                ++running;
            if (i.kind == "forget_corpus") named.push_back(i.payload["corpus"].str());
        }
        if (running > 0) return left + creations.size() + running;
        for (const auto& v : j.values(corpus_name_prefix)) named.push_back(v.second);
        bool all = true;
        for (const auto& c : held)
        {
            if (c.deleted || c.caller != "albireo-training" ||
                std::find(named.begin(), named.end(), c.id) != named.end())
                continue;
            const pseudalis_corpora::result r = corpora.remove(c.id, cancel);
            all = all && (r.ok || r.code == "caller");
        }
        if (!all) return left + creations.size();
        for (const long long id : creations) j.finish(id);
        return left;
    }

    size_t forget_every_corpus(journal& j, pseudalis_corpora& corpora, cancellable* cancel)
    {
        const std::string prefix = corpus_name_prefix;
        std::vector<std::string> sessions;
        for (const auto& v : j.values(prefix))
            if (v.first.size() > prefix.size())
                sessions.push_back(v.first.substr(prefix.size()));
        size_t left = 0;
        for (const std::string& session : sessions)
            if (!forget_corpus(j, corpora, session, cancel))
                ++left;
        // The corpora of the caller that the journal names nowhere, a creation cut short included.
        std::vector<pseudalis_corpora::corpus_entry> held;
        if (corpora.list(held, cancel).ok)
            for (const auto& c : held)
                if (!c.deleted && c.caller == "albireo-training" && !corpora.remove(c.id, cancel).ok)
                    ++left;
        return left;
    }
}
}
