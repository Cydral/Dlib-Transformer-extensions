// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "journal.h"

#include <ctime>
#include <stdexcept>

#include <dlib/sqlite.h>

#include "../../albireo/common/platform.h"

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

        std::vector<char> blob_of(const std::string& s)
        {
            return std::vector<char>(s.begin(), s.end());
        }
    }

    journal::journal(const std::string& path) : path_(path)
    {
        make_dirs(parent_path(path));
        db_.reset(new dlib::database(path));
        db_->exec("PRAGMA busy_timeout = 5000");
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
        db_->exec(
            "CREATE TABLE IF NOT EXISTS intents ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL, session TEXT NOT NULL,"
            " payload TEXT NOT NULL, created INTEGER NOT NULL, done INTEGER NOT NULL DEFAULT 0)");
        db_->exec(
            "CREATE TABLE IF NOT EXISTS named (name TEXT PRIMARY KEY, value TEXT NOT NULL)");
        db_->exec(
            "CREATE TABLE IF NOT EXISTS files ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL, path TEXT NOT NULL UNIQUE,"
            " temp TEXT NOT NULL, planned INTEGER NOT NULL, size INTEGER NOT NULL DEFAULT 0,"
            " sha256 TEXT NOT NULL DEFAULT '', complete INTEGER NOT NULL DEFAULT 0)");
        db_->exec(
            "CREATE TABLE IF NOT EXISTS outbox ("
            " id INTEGER PRIMARY KEY AUTOINCREMENT, session TEXT NOT NULL, kind TEXT NOT NULL,"
            " blob BLOB NOT NULL, created INTEGER NOT NULL)");
        db_->exec(
            "CREATE TABLE IF NOT EXISTS documents ("
            " session TEXT NOT NULL, id TEXT NOT NULL, entry BLOB NOT NULL, used INTEGER NOT NULL,"
            " updated INTEGER NOT NULL, PRIMARY KEY (session, id))");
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
        long long planned)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "INSERT INTO files (session, path, temp, planned) VALUES (?, ?, ?, ?)");
        st.bind(1, session);
        st.bind(2, path);
        st.bind(3, temp);
        st.bind(4, static_cast<dlib::int64>(planned));
        st.exec();
        return static_cast<long long>(db_->last_insert_rowid());
    }

    void journal::complete_file(long long id, long long size, const std::string& sha256)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "UPDATE files SET size = ?, sha256 = ?, complete = 1 WHERE id = ?");
        st.bind(1, static_cast<dlib::int64>(size));
        st.bind(2, sha256);
        st.bind(3, static_cast<dlib::int64>(id));
        st.exec();
    }

    void journal::forget_file(long long id)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "DELETE FROM files WHERE id = ?");
        st.bind(1, static_cast<dlib::int64>(id));
        st.exec();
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

    long long journal::registered_bytes()
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_, "SELECT COALESCE(SUM(MAX(planned, size)), 0) FROM files");
        st.exec();
        return st.move_next() ? st.get_column_as_int64(0) : 0;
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

    bool journal::find_document(const std::string& session, const std::string& id, document_record& d)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        dlib::statement st(*db_,
            "SELECT session, id, entry, used, updated FROM documents WHERE session = ? AND id = ?");
        st.bind(1, session);
        st.bind(2, id);
        st.exec();
        if (!st.move_next()) return false;
        d = document_of(st);
        return true;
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
        dlib::statement st(*db_, "DELETE FROM documents WHERE session = ?");
        st.bind(1, session);
        st.exec();
    }

    void journal::transaction(const std::function<void()>& f)
    {
        std::lock_guard<std::recursive_mutex> lock(m_);
        db_->exec("BEGIN IMMEDIATE");
        try
        {
            f();
            db_->exec("COMMIT");
        }
        catch (...)
        {
            try { db_->exec("ROLLBACK"); } catch (...) {}
            throw;
        }
    }

}
}
