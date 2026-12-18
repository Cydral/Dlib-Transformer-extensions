// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "journal.h"

#include <algorithm>
#include <chrono>
#include <ctime>
#include <fstream>
#include <stdexcept>
#include <thread>

#include <dlib/sqlite.h>

#if defined(_WIN32)
#include <windows.h>
#include <sddl.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "../../albireo/common/platform.h"
#include "../../albireo/host/crypto.h"

namespace albireo
{
namespace training
{

    namespace
    {
        long long now_seconds()
        {
            return static_cast<long long>(std::time(nullptr));
        }

        // The tables of the journal of journal_version, in the order they are made.
        const char* const journal_schema[] = {
            "CREATE TABLE IF NOT EXISTS intents ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, session TEXT NOT NULL,"
            " payload TEXT NOT NULL, created INTEGER NOT NULL, done INTEGER NOT NULL DEFAULT 0)",
            "CREATE INDEX IF NOT EXISTS intents_done ON intents (done, created)",
            "CREATE TABLE IF NOT EXISTS named (name TEXT PRIMARY KEY, value TEXT NOT NULL)",
            "CREATE TABLE IF NOT EXISTS files ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL, path TEXT NOT NULL UNIQUE,"
            " temp TEXT NOT NULL, planned INTEGER NOT NULL, size INTEGER NOT NULL DEFAULT 0,"
            " sha256 TEXT NOT NULL DEFAULT '', complete INTEGER NOT NULL DEFAULT 0)",
            // The files of one area, which a purge, a store and the status read (0.2.0).
            "CREATE INDEX IF NOT EXISTS files_session ON files (session)",
            "CREATE TABLE IF NOT EXISTS outbox ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL, kind TEXT NOT NULL,"
            " blob BLOB NOT NULL, created INTEGER NOT NULL)",
            "CREATE TABLE IF NOT EXISTS documents ("
            " session TEXT NOT NULL, id TEXT NOT NULL, entry BLOB NOT NULL, used INTEGER NOT NULL,"
            " updated INTEGER NOT NULL, PRIMARY KEY (session, id))",
            // The events of the roles (0.10.0), numbered in their order, with their words folded for a search.
            "CREATE TABLE IF NOT EXISTS events ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, at INTEGER NOT NULL, text TEXT NOT NULL,"
            " folded TEXT NOT NULL DEFAULT '')",
            // The listings of the inventories under way (0.15.0), sealed by their corpora, part by part.
            "CREATE TABLE IF NOT EXISTS walks ("
            " session TEXT NOT NULL, part INTEGER NOT NULL, data BLOB NOT NULL, PRIMARY KEY (session, part))"
        };

        /*
            Words folded for a search that ignores case (0.10.0): the capitals of ASCII, of Latin-1 and the ligature
            of French become small letters, which covers the letters of the five languages of the window; every other
            byte stays as it is.
        */
        std::string folded_words(const std::string& text)
        {
            std::string out;
            out.reserve(text.size());
            for (size_t i = 0; i < text.size(); ++i)
            {
                const unsigned char c = static_cast<unsigned char>(text[i]);
                const unsigned char d = i + 1 < text.size() ? static_cast<unsigned char>(text[i + 1]) : 0;
                if (c >= 'A' && c <= 'Z')
                {
                    out += static_cast<char>(c + 32);
                }
                else if (c == 0xC3 && d >= 0x80 && d <= 0x9E && d != 0x97)
                {
                    // From U+00C0 to U+00DE but the sign of multiplication: the small letter is 0x20 further.
                    out += static_cast<char>(c);
                    out += static_cast<char>(d + 0x20);
                    ++i;
                }
                else if (c == 0xC5 && d == 0x92)
                {
                    out += static_cast<char>(c);
                    out += static_cast<char>(0x93);
                    ++i;
                }
                else
                {
                    out += static_cast<char>(c);
                }
            }
            return out;
        }

        // The condition of a choice of events (journal::events()), whose values bind from the index first on.
        std::string events_where(const std::string& role, const std::string& words, bool before)
        {
            std::string where = "1 = 1";
            if (before)
                where += " AND id < ?";
            if (role == "master")
                where += " AND substr(text, 1, 8) = 'master: '";
            else if (role == "student")
                where += " AND substr(text, 1, 9) = 'student: '";
            else if (role == "service")
                where += " AND substr(text, 1, 8) <> 'master: ' AND substr(text, 1, 9) <> 'student: '";
            else if (!role.empty())
                throw std::invalid_argument("journal: no role " + role);
            if (!words.empty())
                where += " AND instr(folded, ?) > 0";
            return where;
        }

        std::string sql_name(const std::string& name)
        {
            std::string out = "\"";
            for (char c : name)
            {
                if (c == '"') out += '"';
                out += c;
            }
            return out + "\"";
        }

        int user_version(dlib::database& db)
        {
            dlib::statement st(db, "PRAGMA user_version");
            st.exec();
            return st.move_next() ? st.get_column_as_int(0) : 0;
        }

        // The tables of a journal, those of SQLite left out, in the order of their names.
        std::vector<std::string> table_names(dlib::database& db)
        {
            std::vector<std::string> out;
            dlib::statement st(db, "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite\\_%' "
                "ESCAPE '\\' ORDER BY name");
            st.exec();
            while (st.move_next())
                out.push_back(st.get_column_as_text(0));
            return out;
        }

        struct column
        {
            std::string name;
            bool required = false;   // NOT NULL without a default, nor the key that numbers the rows
        };

        std::vector<column> columns_of(dlib::database& db, const std::string& table)
        {
            std::vector<column> out;
            dlib::statement st(db, "SELECT name, \"notnull\", dflt_value IS NOT NULL, pk, type "
                "FROM pragma_table_info(?)");
            st.bind(1, table);
            st.exec();
            while (st.move_next())
            {
                column c;
                c.name = st.get_column_as_text(0);
                const bool rowid = st.get_column_as_int(3) == 1 && st.get_column_as_text(4) == "INTEGER";
                c.required = st.get_column_as_int(1) != 0 && st.get_column_as_int(2) == 0 && !rowid;
                out.push_back(c);
            }
            return out;
        }

        /*
            A file made new for SYSTEM and the administrators alone (mode 0600 elsewhere), written in parts: the copies
            of the rows a migration keeps are read by nobody else, whatever the folder lets its readers do.
        */
        class private_file
        {
        public:
            explicit private_file(const std::string& path)
            {
#if defined(_WIN32)
                PSECURITY_DESCRIPTOR sd = nullptr;
                if (ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;FA;;;SY)(A;;FA;;;BA)",
                        SDDL_REVISION_1, &sd, nullptr))
                {
                    SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
                    h_ = CreateFileW(widen(path).c_str(), GENERIC_WRITE, 0, &sa, CREATE_NEW, FILE_ATTRIBUTE_NORMAL,
                        nullptr);
                    LocalFree(sd);
                }
                ok_ = h_ != INVALID_HANDLE_VALUE;
#else
                fd_ = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
                ok_ = fd_ >= 0;
#endif
            }
            ~private_file() { close(); }
            private_file(const private_file&) = delete;
            private_file& operator=(const private_file&) = delete;

            bool write(const char* data, size_t size)
            {
                while (ok_ && size > 0)
                {
                    const size_t part = std::min<size_t>(size, 1u << 20);
#if defined(_WIN32)
                    DWORD written = 0;
                    ok_ = WriteFile(h_, data, static_cast<DWORD>(part), &written, nullptr) && written > 0;
                    const size_t done = written;
#else
                    const ssize_t w = ::write(fd_, data, part);
                    if (w < 0 && errno == EINTR)
                        continue;
                    ok_ = w > 0;
                    const size_t done = w > 0 ? static_cast<size_t>(w) : 0;
#endif
                    data += done;
                    size -= done;
                }
                return ok_;
            }
            bool write(const std::string& text) { return write(text.data(), text.size()); }

            // Brings the file to the disk and closes it; false when a write or the flush failed.
            bool close()
            {
#if defined(_WIN32)
                if (h_ != INVALID_HANDLE_VALUE)
                {
                    ok_ = FlushFileBuffers(h_) && ok_;
                    CloseHandle(h_);
                    h_ = INVALID_HANDLE_VALUE;
                }
#else
                if (fd_ >= 0)
                {
                    ok_ = ::fsync(fd_) == 0 && ok_;
                    ::close(fd_);
                    fd_ = -1;
                }
#endif
                return ok_;
            }

        private:
#if defined(_WIN32)
            HANDLE h_ = INVALID_HANDLE_VALUE;
#else
            int fd_ = -1;
#endif
            bool ok_ = false;
        };

        // Copies a file into a private_file; false when it cannot be read or written whole.
        bool copy_private(const std::string& from, const std::string& to)
        {
            private_file out(to);
            std::vector<char> buffer(1u << 20);
#if defined(_WIN32)
            const HANDLE in = CreateFileW(widen(from).c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
            if (in == INVALID_HANDLE_VALUE)
                return false;
            bool ok = true;
            for (;;)
            {
                DWORD got = 0;
                if (!ReadFile(in, buffer.data(), static_cast<DWORD>(buffer.size()), &got, nullptr))
                {
                    ok = false;
                    break;
                }
                if (got == 0 || !out.write(buffer.data(), got))
                    break;
            }
            CloseHandle(in);
#else
            std::ifstream in(from, std::ios::binary);
            if (!in)
                return false;
            bool ok = true;
            while (in)
            {
                in.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
                const std::streamsize got = in.gcount();
                if (got > 0 && !out.write(buffer.data(), static_cast<size_t>(got)))
                    break;
            }
            ok = !in.bad();
#endif
            return out.close() && ok;
        }

        // A JSON text for a name or a value, as the export writes it.
        std::string json_text(const json& v)
        {
            return v.dump();
        }

        /*
            Copies the rows of a table of the former journal, as SQLite holds each value (an integer, a real, a text,
            a blob or null), into the export, in the form "name": {"columns": [...], "rows": [[...], ...]}, and, when
            the new journal has a table of that name, into it by the names of their columns: a column the new table
            lacks is dropped, a column it adds takes its default, and a row it refuses (a constraint, a column
            without default) is counted. A row that cannot be read ends the reading, the rows read before it kept and
            the failure said in notes; complete receives false then. Returns the counts of the table, empty for a
            table the new journal lacks.
        */
        // A failure to write a row in the new journal that refuses no row (a full disk, a lock, an error of the
        // file): the migration stops, the former journal kept as it was.
        struct write_failure : std::runtime_error
        {
            explicit write_failure(const std::string& what) : std::runtime_error(what) {}
        };

        json copy_table(dlib::database& old, dlib::database* fresh, const std::string& table, private_file& out,
            std::vector<std::string>& notes, bool& complete)
        {
            complete = true;
            const std::vector<column> columns = columns_of(old, table);
            std::vector<column> target;
            if (fresh)
                target = columns_of(*fresh, table);
            json names = json::array();
            for (const column& c : columns)
                names.push_back(c.name);
            // The columns written, by their places among the columns read, and those the new table adds.
            std::vector<size_t> from;
            std::vector<std::string> kept;
            json dropped = json::array(), added = json::array();
            std::string required_missing;
            for (size_t k = 0; k < columns.size(); ++k)
            {
                const bool known = std::any_of(target.begin(), target.end(),
                    [&](const column& c) { return c.name == columns[k].name; });
                if (known)
                {
                    from.push_back(k);
                    kept.push_back(columns[k].name);
                }
                else if (fresh)
                    dropped.push_back(columns[k].name);
            }
            for (const column& c : target)
                if (std::find(kept.begin(), kept.end(), c.name) == kept.end())
                {
                    added.push_back(c.name);
                    if (c.required && required_missing.empty())
                        required_missing = c.name;
                }
            std::unique_ptr<dlib::statement> insert;
            if (fresh && required_missing.empty() && !kept.empty())
            {
                std::string text = "INSERT INTO " + sql_name(table) + " (";
                std::string marks;
                for (size_t k = 0; k < kept.size(); ++k)
                {
                    text += std::string(k ? ", " : "") + sql_name(kept[k]);
                    marks += k ? ", ?" : "?";
                }
                insert.reset(new dlib::statement(*fresh, text + ") VALUES (" + marks + ")"));
            }
            out.write(json_text(json(table)) + ":{\"columns\":" + json_text(names) + ",\"rows\":[");
            long long read = 0, written = 0, refused = 0;
            size_t said = 0;
            if (!columns.empty())
            {
                std::string select = "SELECT ";
                for (size_t k = 0; k < columns.size(); ++k)
                    select += std::string(k ? ", " : "") + "typeof(" + sql_name(columns[k].name) + "), " +
                        sql_name(columns[k].name);
                try
                {
                    dlib::statement st(old, select + " FROM " + sql_name(table));
                    st.exec();
                    while (st.move_next())
                    {
                        json row = json::array();
                        std::vector<std::string> types(columns.size());
                        for (unsigned long k = 0; k < columns.size(); ++k)
                        {
                            types[k] = st.get_column_as_text(2 * k);
                            const unsigned long at = 2 * k + 1;
                            if (types[k] == "integer")
                                row.push_back(json(static_cast<long long>(st.get_column_as_int64(at))));
                            else if (types[k] == "real")
                                row.push_back(json(st.get_column_as_double(at)));
                            else if (types[k] == "text")
                                row.push_back(json(st.get_column_as_text(at)));
                            else if (types[k] == "blob")
                            {
                                const std::vector<char> bytes = st.get_column_as_blob(at);
                                json b = json::object();
                                b["base64"] = base64_encode(std::string(bytes.begin(), bytes.end()));
                                row.push_back(b);
                            }
                            else
                                row.push_back(json());
                        }
                        out.write(std::string(read ? "," : "") + json_text(row));
                        ++read;
                        if (!fresh)
                            continue;
                        if (!insert)
                        {
                            ++refused;
                            continue;
                        }
                        try
                        {
                            for (size_t k = 0; k < from.size(); ++k)
                            {
                                const unsigned long at = static_cast<unsigned long>(k + 1);
                                const unsigned long column_at = static_cast<unsigned long>(2 * from[k] + 1);
                                const std::string& type = types[from[k]];
                                if (type == "integer")
                                    insert->bind_int64(at, st.get_column_as_int64(column_at));
                                else if (type == "real")
                                    insert->bind_double(at, st.get_column_as_double(column_at));
                                else if (type == "text")
                                    insert->bind_text(at, st.get_column_as_text(column_at));
                                else if (type == "blob")
                                    insert->bind_blob(at, st.get_column_as_blob(column_at));
                                else
                                    insert->bind_null(at);
                            }
                            insert->exec();
                            ++written;
                        }
                        catch (const std::exception& e)
                        {
                            // A constraint or the type of a column refuses the row; any other failure stops.
                            const std::string why = e.what();
                            if (why.find("constraint failed") == std::string::npos &&
                                    why.find("datatype mismatch") == std::string::npos)
                                throw write_failure("table " + table + ": " + why);
                            ++refused;
                            if (said++ < 20)
                                notes.push_back("table " + table + ": row " + std::to_string(read) + " refused (" +
                                    why + ")");
                        }
                    }
                }
                catch (const write_failure&)
                {
                    throw;
                }
                catch (const std::exception& e)
                {
                    complete = false;
                    notes.push_back("table " + table + ": reading stopped after " + std::to_string(read) + " rows (" +
                        e.what() + ")");
                }
            }
            out.write("]}");
            if (fresh && !required_missing.empty() && read)
                notes.push_back("table " + table + ": " + std::to_string(read) + " rows refused, the column " +
                    required_missing + " having no value nor default");
            json report = json::object();
            if (!fresh)
                return report;
            report["read"] = read;
            report["written"] = written;
            report["refused"] = refused;
            report["dropped_columns"] = dropped;
            report["added_columns"] = added;
            return report;
        }

        /*
            The lock of the migrations of a journal (<journal>.lock, an empty file that stays, made for SYSTEM and the
            administrators alone, mode 0600 elsewhere), held from the start of migrate_journal() to its end, so that
            two programs never migrate one journal together (the installer, and a service that an interactive user
            starts meanwhile): the second one stops at once. No other account opens the file, which would keep the
            lock from every migration. On Windows the handle opened without sharing holds it, and the system closes it
            when its holder ends, however it ends; a program of those accounts that reads the file for a moment, a
            scanner, is waited for two seconds at most.
        */
        class migration_lock
        {
        public:
            explicit migration_lock(const std::string& journal_path)
            {
                const std::string path = journal_path + ".lock";
#if defined(_WIN32)
                PSECURITY_DESCRIPTOR sd = nullptr;
                if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;FA;;;SY)(A;;FA;;;BA)",
                        SDDL_REVISION_1, &sd, nullptr))
                    throw std::runtime_error("the lock of the migration of the journal " + journal_path +
                        " cannot be taken");
                SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
                DWORD error = ERROR_SUCCESS;
                for (int attempt = 0; attempt < 20; ++attempt)
                {
                    if (attempt)
                        std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    h_ = CreateFileW(widen(path).c_str(), GENERIC_READ | GENERIC_WRITE, 0, &sa, OPEN_ALWAYS,
                        FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
                    if (h_ != INVALID_HANDLE_VALUE)
                        break;
                    error = GetLastError();
                    if (error != ERROR_SHARING_VIOLATION && error != ERROR_ACCESS_DENIED)
                        break;
                }
                LocalFree(sd);
                if (h_ == INVALID_HANDLE_VALUE)
                    throw std::runtime_error(error == ERROR_SHARING_VIOLATION ?
                        "another program migrates the journal " + journal_path :
                        "the lock of the migration of the journal " + journal_path + " cannot be taken");
                // The lock is the file itself, never a link that another program placed there.
                FILE_ATTRIBUTE_TAG_INFO tag = {};
                if (!GetFileInformationByHandleEx(h_, FileAttributeTagInfo, &tag, sizeof(tag)) ||
                    (tag.FileAttributes & (FILE_ATTRIBUTE_REPARSE_POINT | FILE_ATTRIBUTE_DIRECTORY)))
                {
                    CloseHandle(h_);
                    throw std::runtime_error("the lock of the migration of the journal " + journal_path +
                        " is not a file");
                }
#else
                fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
                if (fd_ < 0)
                    throw std::runtime_error("the lock of the migration of the journal " + journal_path +
                        " cannot be taken");
                if (::flock(fd_, LOCK_EX | LOCK_NB) != 0)
                {
                    ::close(fd_);
                    throw std::runtime_error("another program migrates the journal " + journal_path);
                }
#endif
            }
            ~migration_lock()
            {
#if defined(_WIN32)
                CloseHandle(h_);
#else
                ::close(fd_);
#endif
            }
            migration_lock(const migration_lock&) = delete;
            migration_lock& operator=(const migration_lock&) = delete;

        private:
#if defined(_WIN32)
            HANDLE h_ = INVALID_HANDLE_VALUE;
#else
            int fd_ = -1;
#endif
        };

        // A folder made new for SYSTEM and the administrators alone, what it holds inheriting it; mode 0700 elsewhere.
        bool make_private_folder(const std::string& path)
        {
#if defined(_WIN32)
            PSECURITY_DESCRIPTOR sd = nullptr;
            if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)",
                    SDDL_REVISION_1, &sd, nullptr))
                return false;
            SECURITY_ATTRIBUTES sa = {sizeof(sa), sd, FALSE};
            const bool made = CreateDirectoryW(widen(path).c_str(), &sa) != 0;
            LocalFree(sd);
            return made;
#else
            return ::mkdir(path.c_str(), 0700) == 0;
#endif
        }

        // Moves a file over another, again for a moment when another program (a scanner) holds one of them.
        bool rename_with_patience(const std::string& from, const std::string& to)
        {
            for (int attempt = 0; attempt < 10; ++attempt)
            {
                if (rename_file(from, to))
                    return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            }
            return false;
        }

        // The name of the folder of a migration made at the time given, in UTC: the names sort as their times.
        std::string migration_time(std::time_t t)
        {
            std::tm tm;
#if defined(_WIN32)
            gmtime_s(&tm, &t);
#else
            gmtime_r(&t, &tm);
#endif
            char text[32];
            std::strftime(text, sizeof(text), "%Y%m%d-%H%M%S", &tm);
            return text;
        }

        std::string migration_stamp()
        {
            return migration_time(std::time(nullptr)) + "-" + random_hex(4);
        }

        // Whether a name is that of the folder of a migration (migration_stamp()).
        bool migration_folder_name(const std::string& name)
        {
            return name.size() >= 15 && name[8] == '-' && name.find_first_not_of("0123456789-abcdef") ==
                std::string::npos;
        }

        std::vector<char> blob_of(const std::string& s)
        {
            return std::vector<char>(s.begin(), s.end());
        }
    }

    journal::journal(const std::string& path) : path_(path)
    {
        make_dirs(parent_path(path));
        // A journal of a former version comes to this one first; a new one takes the tables of this version.
        try
        {
            migration_ = migrate_journal(path);
        }
        catch (const dlib::sqlite_error& e)
        {
            // SQLite names no file: the log of the service says which journal could not come to this version.
            throw std::runtime_error("the journal " + path + " cannot come to this version: " + e.what());
        }
        db_.reset(new dlib::database(path));
        db_->exec("PRAGMA busy_timeout = 5000");
        const bool fresh = table_names(*db_).empty();
        if (fresh)
            db_->exec("PRAGMA auto_vacuum = INCREMENTAL");
        db_->exec("PRAGMA journal_mode = WAL");
        db_->exec("PRAGMA synchronous = FULL");
        db_->exec("PRAGMA secure_delete = ON");
        {
            dlib::statement st(*db_, "PRAGMA quick_check");
            st.exec();
            const std::string result = st.move_next() ? st.get_column_as_text(0) : std::string("no answer");
            if (result != "ok")
                throw std::runtime_error("database disk image is malformed (" + result + ")");
        }
        // A new journal takes the version of its tables first: cut short there, it is still of this version.
        if (fresh)
            db_->exec("PRAGMA user_version = " + std::to_string(journal_version));
        for (const char* statement : journal_schema)
            db_->exec(statement);
    }

    journal::~journal() {}

    long long journal::begin(const std::string& kind, const std::string& session, const json& payload)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "INSERT INTO intents (kind, session, payload, created) VALUES (?, ?, ?, ?)");
        st.bind(1, kind);
        st.bind(2, session);
        st.bind(3, payload.dump());
        st.bind(4, static_cast<dlib::int64>(now_seconds()));
        st.exec();
        return static_cast<long long>(db_->last_insert_rowid());
    }

    void journal::finish(long long id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "UPDATE intents SET done = 1 WHERE id = ?");
        st.bind(1, static_cast<dlib::int64>(id));
        st.exec();
        prune(now_seconds() - intent_days * 86400LL);
    }

    long long journal::intents_held()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT COUNT(*) FROM intents");
        st.exec();
        return st.move_next() ? static_cast<long long>(st.get_column_as_int64(0)) : 0;
    }

    void journal::prune(long long before)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "DELETE FROM intents WHERE done = 1 AND created < ?");
        st.bind(1, static_cast<dlib::int64>(before));
        st.exec();
    }

    std::vector<intent> journal::pending()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        std::vector<intent> out;
        dlib::statement st(*db_, "SELECT id, kind, session, payload, created FROM intents WHERE done = 0 ORDER BY id");
        st.exec();
        while (st.move_next())
        {
            intent i;
            i.id = st.get_column_as_int64(0);
            i.kind = st.get_column_as_text(1);
            i.session = st.get_column_as_text(2);
            i.payload = json::parse_or_null(st.get_column_as_text(3));
            i.created = st.get_column_as_int64(4);
            out.push_back(i);
        }
        return out;
    }

    void journal::put(const std::string& name, const std::string& value)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "INSERT INTO named (name, value) VALUES (?, ?) "
            "ON CONFLICT(name) DO UPDATE SET value = excluded.value");
        st.bind(1, name);
        st.bind(2, value);
        st.exec();
    }

    bool journal::get(const std::string& name, std::string& value)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT value FROM named WHERE name = ?");
        st.bind(1, name);
        st.exec();
        if (!st.move_next())
            return false;
        value = st.get_column_as_text(0);
        return true;
    }

    void journal::erase(const std::string& name)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "DELETE FROM named WHERE name = ?");
        st.bind(1, name);
        st.exec();
    }

    void journal::erase_prefix(const std::string& prefix)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        // substr() of the bytes: the patterns of LIKE would read the characters _ and % of a name,
        // and substr() of the text counts characters.
        dlib::statement st(*db_, "DELETE FROM named WHERE substr(CAST(name AS BLOB), 1, ?) = CAST(? AS BLOB)");
        st.bind(1, static_cast<dlib::int64>(prefix.size()));
        st.bind(2, prefix);
        st.exec();
    }

    std::vector<std::pair<std::string, std::string>> journal::values(const std::string& prefix)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT name, value FROM named WHERE substr(CAST(name AS BLOB), 1, ?) = "
            "CAST(? AS BLOB) ORDER BY name");
        st.bind(1, static_cast<dlib::int64>(prefix.size()));
        st.bind(2, prefix);
        st.exec();
        std::vector<std::pair<std::string, std::string>> out;
        while (st.move_next())
            out.emplace_back(st.get_column_as_text(0), st.get_column_as_text(1));
        return out;
    }

    long long journal::enter_file(const std::string& session, const std::string& path, const std::string& temp,
        long long planned, const std::string& sha256, long long budget)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (budget >= 0 && registered_bytes() + planned > budget)
            return -1;
        dlib::statement st(*db_, "INSERT INTO files (session, path, temp, planned, sha256) VALUES (?, ?, ?, ?, ?)");
        st.bind(1, session);
        st.bind(2, path);
        st.bind(3, temp);
        st.bind(4, static_cast<dlib::int64>(planned));
        st.bind(5, sha256);
        st.exec();
        // The total follows from what the row holds, known before the write: no statement after it can miss it.
        if (registered_total_ >= 0)
            registered_total_ += std::max<long long>(0, planned);
        return static_cast<long long>(db_->last_insert_rowid());
    }

    long long journal::held_by(long long id)
    {
        // The caller holds m_. What the registry counts for a file: the larger of its reservation and its size.
        dlib::statement st(*db_, "SELECT MAX(planned, size) FROM files WHERE id = ?");
        st.bind(1, static_cast<dlib::int64>(id));
        st.exec();
        return st.move_next() ? std::max<long long>(0, st.get_column_as_int64(0)) : 0;
    }

    void journal::complete_file(long long id, long long size, const std::string& sha256)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        // What the row holds before the write, from which the total follows: no statement after it can miss it.
        bool found = false;
        long long planned = 0, before = 0;
        if (registered_total_ >= 0)
        {
            dlib::statement q(*db_, "SELECT planned, size FROM files WHERE id = ?");
            q.bind(1, static_cast<dlib::int64>(id));
            q.exec();
            if (q.move_next())
            {
                found = true;
                planned = q.get_column_as_int64(0);
                before = std::max<long long>(0, std::max<long long>(planned, q.get_column_as_int64(1)));
            }
        }
        dlib::statement st(*db_, "UPDATE files SET size = ?, sha256 = ?, complete = 1 WHERE id = ?");
        st.bind(1, static_cast<dlib::int64>(size));
        st.bind(2, sha256);
        st.bind(3, static_cast<dlib::int64>(id));
        st.exec();
        if (registered_total_ >= 0 && found)
            registered_total_ += std::max<long long>(0, std::max(planned, size)) - before;
    }

    void journal::forget_file(long long id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        const long long before = registered_total_ >= 0 ? held_by(id) : 0;
        dlib::statement st(*db_, "DELETE FROM files WHERE id = ?");
        st.bind(1, static_cast<dlib::int64>(id));
        st.exec();
        if (registered_total_ >= 0)
            registered_total_ -= before;
    }

    namespace
    {
        file_entry entry_of(dlib::statement& st)
        {
            file_entry e;
            e.id = st.get_column_as_int64(0);
            e.session = st.get_column_as_text(1);
            e.path = st.get_column_as_text(2);
            e.temp = st.get_column_as_text(3);
            e.planned = st.get_column_as_int64(4);
            e.size = st.get_column_as_int64(5);
            e.sha256 = st.get_column_as_text(6);
            e.complete = st.get_column_as_int64(7) != 0;
            return e;
        }
    }

    std::vector<file_entry> journal::files(const std::string& session)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        std::vector<file_entry> out;
        const char* all = "SELECT id, session, path, temp, planned, size, sha256, complete FROM files ORDER BY id";
        const char* one = "SELECT id, session, path, temp, planned, size, sha256, complete FROM files "
            "WHERE session = ? ORDER BY id";
        dlib::statement st(*db_, session.empty() ? all : one);
        if (!session.empty())
            st.bind(1, session);
        st.exec();
        while (st.move_next())
            out.push_back(entry_of(st));
        return out;
    }

    bool journal::find_file(const std::string& path, file_entry& entry)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT id, session, path, temp, planned, size, sha256, complete FROM files "
            "WHERE path = ?");
        st.bind(1, path);
        st.exec();
        if (!st.move_next())
            return false;
        entry = entry_of(st);
        return true;
    }

    long long journal::area_bytes(const std::string& session)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT COALESCE(SUM(CASE WHEN complete THEN size ELSE planned END), 0) FROM files "
            "WHERE session = ?");
        st.bind(1, session);
        st.exec();
        return st.move_next() ? st.get_column_as_int64(0) : 0;
    }

    long long journal::registered_bytes()
    {
        /*
            The total kept as the registry changes (0.10.0), read from the table once, and again after a transaction
            rolled back: a writing of the workspace and the state of its storage read it without walking the table.
        */
        std::lock_guard<std::recursive_mutex> lock(m_);
        if (registered_total_ < 0)
        {
            dlib::statement st(*db_, "SELECT COALESCE(SUM(MAX(planned, size)), 0) FROM files");
            st.exec();
            registered_total_ = st.move_next() ? st.get_column_as_int64(0) : 0;
        }
        return registered_total_;
    }

    long long journal::enqueue(const std::string& session, const std::string& kind, const std::string& blob)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "INSERT INTO outbox (session, kind, blob, created) VALUES (?, ?, ?, ?)");
        st.bind(1, session);
        st.bind(2, kind);
        st.bind_blob(3, blob_of(blob));
        st.bind(4, static_cast<dlib::int64>(now_seconds()));
        st.exec();
        return static_cast<long long>(db_->last_insert_rowid());
    }

    std::vector<outgoing> journal::outbox()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        std::vector<outgoing> out;
        dlib::statement st(*db_, "SELECT id, session, kind, blob, created FROM outbox ORDER BY id");
        st.exec();
        while (st.move_next())
        {
            outgoing o;
            o.id = st.get_column_as_int64(0);
            o.session = st.get_column_as_text(1);
            o.kind = st.get_column_as_text(2);
            const std::vector<char> b = st.get_column_as_blob(3);
            o.blob.assign(b.begin(), b.end());
            o.created = st.get_column_as_int64(4);
            out.push_back(o);
        }
        return out;
    }

    void journal::acknowledge(long long id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "DELETE FROM outbox WHERE id = ?");
        st.bind(1, static_cast<dlib::int64>(id));
        st.exec();
    }

    void journal::put_document(const document_record& d)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "INSERT INTO documents (session, id, entry, used, updated) VALUES (?, ?, ?, ?, ?) "
            "ON CONFLICT(session, id) DO UPDATE SET entry = excluded.entry, used = excluded.used, "
            "updated = excluded.updated");
        st.bind(1, d.session);
        st.bind(2, d.id);
        st.bind_blob(3, blob_of(d.entry));
        st.bind(4, static_cast<dlib::int64>(d.used ? 1 : 0));
        st.bind(5, static_cast<dlib::int64>(d.updated));
        st.exec();
    }

    namespace
    {
        document_record document_of(dlib::statement& st)
        {
            document_record d;
            d.session = st.get_column_as_text(0);
            d.id = st.get_column_as_text(1);
            const std::vector<char> b = st.get_column_as_blob(2);
            d.entry.assign(b.begin(), b.end());
            d.used = st.get_column_as_int64(3) != 0;
            d.updated = st.get_column_as_int64(4);
            return d;
        }
    }

    std::vector<document_record> journal::documents(const std::string& session)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        std::vector<document_record> out;
        dlib::statement st(*db_,
            "SELECT session, id, entry, used, updated FROM documents WHERE session = ? ORDER BY id");
        st.bind(1, session);
        st.exec();
        while (st.move_next()) out.push_back(document_of(st));
        return out;
    }

    bool journal::holds_documents(const std::string& session)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT 1 FROM documents WHERE session = ? AND used <> 0 LIMIT 1");
        st.bind(1, session);
        st.exec();
        return st.move_next();
    }

    void journal::forget_document(const std::string& session, const std::string& id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "DELETE FROM documents WHERE session = ? AND id = ?");
        st.bind(1, session);
        st.bind(2, id);
        st.exec();
    }

    void journal::erase_documents(const std::string& session)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        transaction([&] {
            dlib::statement st(*db_, "DELETE FROM documents WHERE session = ?");
            st.bind(1, session);
            st.exec();
            erase_walk(session);
            // The first document of the slice its corpus feeds and the tokens trained on it (student_corpus, 0.15.0).
            erase("corpus slice\n" + session);
        });
    }

    void journal::put_walk(const std::string& session, const std::vector<std::pair<long long, std::string>>& parts)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        transaction([&] {
            for (const auto& p : parts)
            {
                dlib::statement st(*db_, "INSERT INTO walks (session, part, data) VALUES (?, ?, ?) "
                    "ON CONFLICT(session, part) DO UPDATE SET data = excluded.data");
                st.bind(1, session);
                st.bind(2, static_cast<dlib::int64>(p.first));
                st.bind_blob(3, blob_of(p.second));
                st.exec();
            }
        });
    }

    std::vector<std::pair<long long, std::string>> journal::walk_parts(const std::string& session)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT part, data FROM walks WHERE session = ? ORDER BY part");
        st.bind(1, session);
        st.exec();
        std::vector<std::pair<long long, std::string>> out;
        while (st.move_next())
        {
            const std::vector<char> data = st.get_column_as_blob(1);
            out.emplace_back(static_cast<long long>(st.get_column_as_int64(0)), std::string(data.begin(), data.end()));
        }
        return out;
    }

    bool journal::walk_part(const std::string& session, long long part, std::string& data)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT data FROM walks WHERE session = ? AND part = ?");
        st.bind(1, session);
        st.bind(2, static_cast<dlib::int64>(part));
        st.exec();
        if (!st.move_next())
            return false;
        const std::vector<char> b = st.get_column_as_blob(0);
        data.assign(b.begin(), b.end());
        return true;
    }

    long long journal::walk_part_count(const std::string& session)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT COUNT(*) FROM walks WHERE session = ?");
        st.bind(1, session);
        st.exec();
        return st.move_next() ? static_cast<long long>(st.get_column_as_int64(0)) : 0;
    }

    void journal::erase_walk(const std::string& session, long long from_part)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "DELETE FROM walks WHERE session = ? AND part >= ?");
        st.bind(1, session);
        st.bind(2, static_cast<dlib::int64>(from_part));
        st.exec();
    }

    void journal::add_events(const std::vector<std::pair<long long, std::string>>& events, long long keep)
    {
        if (events.empty())
            return;
        std::lock_guard<std::recursive_mutex> lock(m_);
        transaction([&] {
            for (const auto& e : events)
            {
                dlib::statement st(*db_, "INSERT INTO events (at, text, folded) VALUES (?, ?, ?)");
                st.bind(1, static_cast<dlib::int64>(e.first));
                st.bind(2, e.second);
                st.bind(3, folded_words(e.second));
                st.exec();
            }
            dlib::statement trim(*db_, "DELETE FROM events WHERE id <= (SELECT MAX(id) FROM events) - ?");
            trim.bind(1, static_cast<dlib::int64>(std::max<long long>(1, keep)));
            trim.exec();
        });
    }

    std::vector<journal_event> journal::events(long long before, size_t count, const std::string& role,
        const std::string& words)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT id, at, text FROM events WHERE " + events_where(role, words, before > 0) +
            " ORDER BY id DESC LIMIT ?");
        int k = 1;
        if (before > 0)
            st.bind(k++, static_cast<dlib::int64>(before));
        if (!words.empty())
            st.bind(k++, folded_words(words));
        st.bind(k, static_cast<dlib::int64>(count));
        st.exec();
        std::vector<journal_event> out;
        while (st.move_next())
        {
            journal_event e;
            e.id = st.get_column_as_int64(0);
            e.at = st.get_column_as_int64(1);
            e.text = st.get_column_as_text(2);
            out.push_back(e);
        }
        return out;
    }

    long long journal::count_events(const std::string& role, const std::string& words)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT COUNT(*) FROM events WHERE " + events_where(role, words, false));
        if (!words.empty())
            st.bind(1, folded_words(words));
        st.exec();
        return st.move_next() ? st.get_column_as_int64(0) : 0;
    }

    void journal::clear_events()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        db_->exec("DELETE FROM events");
    }

    void journal::transaction(const std::function<void()>& f)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        // A transaction within another one is part of it (0.10.0): the outer one keeps or undoes everything.
        if (transaction_depth_ > 0)
        {
            ++transaction_depth_;
            try
            {
                f();
            }
            catch (...)
            {
                --transaction_depth_;
                throw;
            }
            --transaction_depth_;
            return;
        }
        db_->exec("BEGIN IMMEDIATE");
        transaction_depth_ = 1;
        try
        {
            f();
            transaction_depth_ = 0;
            db_->exec("COMMIT");
        }
        catch (...)
        {
            transaction_depth_ = 0;
            try { db_->exec("ROLLBACK"); } catch (...) {}
            // What the registry holds is read again from the table.
            registered_total_ = -1;
            throw;
        }
    }

    void journal::compact()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        // The pragma frees one page at each step: it runs to its end. The log of write-ahead empties then too.
        dlib::statement st(*db_, "PRAGMA incremental_vacuum");
        st.exec();
        while (st.move_next())
        {
        }
        db_->exec("PRAGMA wal_checkpoint(TRUNCATE)");
    }

    json migrate_journal(const std::string& path)
    {
        json report = json::object();
        report["from"] = journal_version;
        report["to"] = journal_version;
        if (!file_exists(path))
            return report;
        const migration_lock lock(path);
        // A migration whose program ended before its report (stopped, killed) never replaced the journal, its report
        // being written before the rename: its copies of the rows go, the former journal being whole.
        const std::string root = join_path(parent_path(path), "migration");
        for (const std::string& name : list_dir(root))
            if (migration_folder_name(name) && dir_exists(join_path(root, name)) &&
                    !file_exists(join_path(join_path(root, name), "report.json")))
                remove_tree(join_path(root, name));
        int from = journal_version;
        std::vector<std::string> tables;
        json sequences = json::object();
        {
            dlib::database old(path);
            old.exec("PRAGMA busy_timeout = 5000");
            old.exec("PRAGMA temp_store = MEMORY");
            tables = table_names(old);
            from = user_version(old);
            // A journal written before the versions holds tables at version 0; an empty one takes this version.
            if (from == 0)
                from = tables.empty() ? journal_version : 1;
            if (from > journal_version)
                throw std::runtime_error("the journal " + path + " was written by a later version of the component "
                    "(version " + std::to_string(from) + "; this one reads version " + std::to_string(journal_version) +
                    ")");
            report["from"] = from;
            if (from == journal_version)
                return report;
            // Every write reaches the file itself before it is copied, its log of write-ahead emptied.
            old.exec("PRAGMA wal_checkpoint(TRUNCATE)");
            // The numbers the tables of AUTOINCREMENT gave last, so that the new journal gives none of them again.
            try
            {
                dlib::statement st(old, "SELECT name, seq FROM sqlite_sequence");
                st.exec();
                while (st.move_next())
                    sequences[st.get_column_as_text(0)] = static_cast<long long>(st.get_column_as_int64(1));
            }
            catch (const std::exception&)
            {
                // A journal without such a table has given no number yet.
            }
        }
        // A log of write-ahead the former file still has would be read with the new one: the migration waits.
        if (file_exists(path + "-wal") && file_size(path + "-wal") > 0)
            throw std::runtime_error("the journal " + path + " is still open: its migration waits");
        remove_file(path + "-wal");
        remove_file(path + "-shm");
        // The former file, its export and the new file stand together for a moment: room for three of them.
        const uint64_t size = file_size(path);
        const uint64_t needed = 3 * size + (16u << 20);
        if (free_disk_space(parent_path(path)) < needed)
            throw std::runtime_error("the disk of " + path + " lacks " + std::to_string(needed >> 20) +
                " MiB free for the migration of the journal");
        const std::string folder = join_path(root, migration_stamp());
        if ((!dir_exists(root) && !make_dirs(root)) || !make_private_folder(folder))
            throw std::runtime_error("the folder of the migration of the journal cannot be made: " + folder);
        const std::string fresh = path + ".new";
        try
        {
            const std::string backup = join_path(folder, file_name(path) + ".v" + std::to_string(from));
            if (!copy_private(path, backup))
                throw std::runtime_error("the former journal cannot be copied in " + folder);
            for (const char* suffix : {"", "-journal", "-wal", "-shm"})
                remove_file(fresh + suffix);
            std::vector<std::string> notes;
            json counts = json::object();
            bool partial = false;
            {
                private_file out(join_path(folder, "export.json.part"));
                out.write("{\"format\":\"albireo-training journal\",\"version\":" + std::to_string(from) +
                    ",\"exported\":" + std::to_string(now_seconds()) + ",\"tables\":{");
                dlib::database old(path);
                old.exec("PRAGMA busy_timeout = 5000");
                old.exec("PRAGMA query_only = ON");
                // No file of SQLite outside the folder of the journal: the temporary folder of the environment of an
                // installer may belong to its unelevated programs.
                old.exec("PRAGMA temp_store = MEMORY");
                dlib::database db(fresh);
                db.exec("PRAGMA auto_vacuum = INCREMENTAL");
                db.exec("PRAGMA journal_mode = DELETE");
                db.exec("PRAGMA temp_store = MEMORY");
                for (const char* statement : journal_schema)
                    db.exec(statement);
                const std::vector<std::string> made = table_names(db);
                db.exec("BEGIN");
                for (size_t k = 0; k < tables.size(); ++k)
                {
                    const std::string& table = tables[k];
                    const bool kept = std::find(made.begin(), made.end(), table) != made.end();
                    bool complete = true;
                    if (k)
                        out.write(",");
                    try
                    {
                        const json c = copy_table(old, kept ? &db : nullptr, table, out, notes, complete);
                        if (kept)
                            counts[table] = c;
                        else
                            notes.push_back("table " + table + ": dropped, its rows kept in export.json");
                    }
                    catch (const write_failure&)
                    {
                        throw;
                    }
                    catch (const std::exception& e)
                    {
                        // A table that cannot be read at all: none of its rows comes, and the export stays whole.
                        complete = false;
                        out.write(json_text(json(table)) + ":{\"columns\":[],\"rows\":[]}");
                        notes.push_back("table " + table + ": not read (" + std::string(e.what()) + ")");
                    }
                    partial = partial || (kept && !complete);
                }
                for (const auto& q : sequences.items())
                {
                    if (std::find(made.begin(), made.end(), q.first) == made.end())
                        continue;
                    dlib::statement up(db, "UPDATE sqlite_sequence SET seq = ? WHERE name = ? AND seq < ?");
                    up.bind_int64(1, q.second.as_int());
                    up.bind_text(2, q.first);
                    up.bind_int64(3, q.second.as_int());
                    up.exec();
                    dlib::statement in(db, "INSERT INTO sqlite_sequence (name, seq) SELECT ?, ? WHERE NOT EXISTS "
                        "(SELECT 1 FROM sqlite_sequence WHERE name = ?)");
                    in.bind_text(1, q.first);
                    in.bind_int64(2, q.second.as_int());
                    in.bind_text(3, q.first);
                    in.exec();
                }
                db.exec("COMMIT");
                db.exec("PRAGMA user_version = " + std::to_string(journal_version));
                dlib::statement st(db, "PRAGMA quick_check");
                st.exec();
                if (!st.move_next() || st.get_column_as_text(0) != "ok")
                    throw std::runtime_error("the journal made by the migration does not pass its check");
                out.write("}}");
                if (!out.close())
                    throw std::runtime_error("the export of the journal cannot be written in " + folder);
            }
            if (!rename_with_patience(join_path(folder, "export.json.part"), join_path(folder, "export.json")))
                throw std::runtime_error("the export of the journal cannot be written in " + folder);
            // The reading of the former file left no log behind it, which the new file would take for its own.
            if (file_exists(path + "-wal") && file_size(path + "-wal") > 0)
                throw std::runtime_error("the journal " + path + " was opened during its migration");
            remove_file(path + "-wal");
            remove_file(path + "-shm");
            json said = json::array();
            for (const std::string& n : notes)
                said.push_back(n);
            report["folder"] = folder;
            report["backup"] = backup;
            report["tables"] = counts;
            report["notes"] = said;
            // Rows of the tables of this version that could not be read: what remained readable is kept, and said.
            report["partial"] = partial;
            /*
                The report reaches the disk before the new file takes the place of the former one: a folder without
                report is a migration that never replaced the journal, which the next one removes, and the folder of
                a migration that replaced it keeps the copy of the former journal, whenever its program ends.
            */
            if (!write_file_restricted(join_path(folder, "report.json"), report.dump()))
                throw std::runtime_error("the report of the migration of the journal cannot be written in " + folder);
            // The new file takes the place of the former one in one rename, once whole.
            if (!rename_with_patience(fresh, path))
                throw std::runtime_error("the journal made by the migration cannot take the place of " + path);
        }
        catch (...)
        {
            // A migration that fails leaves the former journal as it was, and no copy of its rows.
            remove_tree(folder);
            for (const char* suffix : {"", "-journal", "-wal", "-shm"})
                remove_file(fresh + suffix);
            throw;
        }
        write_file_restricted(join_path(root, "last.json"), report.dump());
        // The last migrations stay.
        std::vector<std::string> kept;
        for (const std::string& name : list_dir(root))
            if (migration_folder_name(name) && dir_exists(join_path(root, name)))
                kept.push_back(name);
        std::sort(kept.begin(), kept.end());
        for (size_t k = 0; k + migrations_kept < kept.size(); ++k)
            remove_tree(join_path(root, kept[k]));
        return report;
    }

    size_t retire_migration_copies(const std::string& path, long long before)
    {
        size_t left = 0;
        const std::string root = join_path(parent_path(path), "migration");
        const std::string limit = migration_time(static_cast<std::time_t>(before));
        for (const std::string& name : list_dir(root))
        {
            const std::string folder = join_path(root, name);
            if (!migration_folder_name(name) || name.compare(0, limit.size(), limit) >= 0 || !dir_exists(folder))
                continue;
            for (const std::string& file : list_dir(folder))
                if ((file.compare(0, 11, "export.json") == 0 ||
                        file.compare(0, file_name(path).size() + 2, file_name(path) + ".v") == 0) &&
                        !remove_file(join_path(folder, file)))
                    ++left;
        }
        return left;
    }

}
}
