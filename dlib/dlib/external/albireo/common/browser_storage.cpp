// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.

#include "browser_storage.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <initializer_list>

#include "platform.h"

namespace albireo
{
namespace browser_storage
{

    namespace
    {
        // The largest index of a cache storage of Chromium, and the largest database of a cache of Firefox, read.
        const uint64_t index_bytes = 1u << 20;
        const uint64_t cache_bytes = 64u << 20;

        // The name of the copy of the records in the cache storage (web/js/backup.js), the root of its addresses,
        // and the name of the database of the application (web/js/store.js).
        const char* const copy_name = "albireo-copy";
        const char* const copy_root = "/albireo-copy/";
        const char* const database_name = "albireo";

        // The repositories of the storage of Firefox that hold folders of origins.
        const char* const firefox_repositories[] = { "default", "temporary", "permanent", "persistent" };

        // A browser and the folder of its profiles, by its parts under a folder of the application data.
        struct browser_root
        {
            const char* browser;
            const char* parts[4];
        };

        // The folders of the user data of the browsers of the Chromium family, in AppData\Local.
        const browser_root chromium_local[] = {
            { "Microsoft Edge", { "Microsoft", "Edge", "User Data" } },
            { "Microsoft Edge Beta", { "Microsoft", "Edge Beta", "User Data" } },
            { "Microsoft Edge Dev", { "Microsoft", "Edge Dev", "User Data" } },
            { "Microsoft Edge Canary", { "Microsoft", "Edge SxS", "User Data" } },
            { "Google Chrome", { "Google", "Chrome", "User Data" } },
            { "Google Chrome Beta", { "Google", "Chrome Beta", "User Data" } },
            { "Google Chrome Dev", { "Google", "Chrome Dev", "User Data" } },
            { "Google Chrome Canary", { "Google", "Chrome SxS", "User Data" } },
            { "Chromium", { "Chromium", "User Data" } },
            { "Brave", { "BraveSoftware", "Brave-Browser", "User Data" } },
            { "Brave Beta", { "BraveSoftware", "Brave-Browser-Beta", "User Data" } },
            { "Brave Nightly", { "BraveSoftware", "Brave-Browser-Nightly", "User Data" } },
            { "Vivaldi", { "Vivaldi", "User Data" } },
            { "Yandex Browser", { "Yandex", "YandexBrowser", "User Data" } },
        };

        // Opera keeps its profiles in AppData\Roaming, its first profile in the folder itself.
        const browser_root chromium_roaming[] = {
            { "Opera", { "Opera Software", "Opera Stable" } },
            { "Opera GX", { "Opera Software", "Opera GX Stable" } },
        };

        // The folders of the browsers of the Firefox family, which hold Profiles and profiles.ini, in AppData\Roaming.
        const browser_root firefox_roaming[] = {
            { "Mozilla Firefox", { "Mozilla", "Firefox" } },
            { "LibreWolf", { "librewolf" } },
            { "Waterfox", { "Waterfox" } },
            { "Floorp", { "Floorp" } },
            { "Zen", { "zen" } },
        };

        std::string under(const std::string& root, std::initializer_list<const char*> parts)
        {
            std::string p = root;
            for (const char* part : parts) p = join_path(p, part);
            return p;
        }

        // The folder of the profiles of the browser r under a folder of the application data.
        std::string root_of(const std::string& data, const browser_root& r)
        {
            std::string p = data;
            for (const char* part : r.parts)
                if (part) p = join_path(p, part);
            return p;
        }

        bool all_digits(const std::string& s, size_t max_size)
        {
            if (s.empty() || s.size() > max_size) return false;
            for (char c : s)
                if (c < '0' || c > '9') return false;
            return true;
        }

        bool starts_with(const std::string& s, const std::string& head)
        {
            return s.size() >= head.size() && s.compare(0, head.size(), head) == 0;
        }

        std::string replaced(std::string s, char from, char to)
        {
            std::replace(s.begin(), s.end(), from, to);
            return s;
        }

        // The UTF-16 code units of an ASCII text, low byte first, as Firefox binds the names of its caches.
        std::string utf16le(const std::string& ascii)
        {
            std::string out;
            for (char c : ascii)
            {
                out += c;
                out += '\0';
            }
            return out;
        }

        uint32_t rotl(uint32_t x, int n) { return (x << n) | (x >> (32 - n)); }

        // The SHA-1 digest of data in lowercase hexadecimal, which names the cache storage of an origin in Chromium.
        std::string sha1_hex(const std::string& data)
        {
            uint32_t h[5] = { 0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, 0xC3D2E1F0u };
            std::string m = data;
            const uint64_t bits = static_cast<uint64_t>(data.size()) * 8;
            m += static_cast<char>(0x80);
            while (m.size() % 64 != 56) m += '\0';
            for (int i = 7; i >= 0; --i) m += static_cast<char>((bits >> (i * 8)) & 0xff);
            for (size_t block = 0; block < m.size(); block += 64)
            {
                uint32_t w[80];
                for (int i = 0; i < 16; ++i)
                {
                    const unsigned char* b = reinterpret_cast<const unsigned char*>(m.data() + block + 4 * i);
                    w[i] = (uint32_t(b[0]) << 24) | (uint32_t(b[1]) << 16) | (uint32_t(b[2]) << 8) | uint32_t(b[3]);
                }
                for (int i = 16; i < 80; ++i) w[i] = rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
                uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
                for (int i = 0; i < 80; ++i)
                {
                    uint32_t f, k;
                    if (i < 20)
                    {
                        f = (b & c) | (~b & d);
                        k = 0x5A827999u;
                    }
                    else if (i < 40)
                    {
                        f = b ^ c ^ d;
                        k = 0x6ED9EBA1u;
                    }
                    else if (i < 60)
                    {
                        f = (b & c) | (b & d) | (c & d);
                        k = 0x8F1BBCDCu;
                    }
                    else
                    {
                        f = b ^ c ^ d;
                        k = 0xCA62C1D6u;
                    }
                    const uint32_t t = rotl(a, 5) + f + e + k + w[i];
                    e = d;
                    d = c;
                    c = rotl(b, 30);
                    b = a;
                    a = t;
                }
                h[0] += a;
                h[1] += b;
                h[2] += c;
                h[3] += d;
                h[4] += e;
            }
            static const char hex[] = "0123456789abcdef";
            std::string out;
            for (uint32_t v : h)
                for (int shift = 28; shift >= 0; shift -= 4) out += hex[(v >> shift) & 0xf];
            return out;
        }

        /*
            Whether file is a file of the IndexedDB database whose name gives part (firefox_database_part()): the
            number that hashes the name, part, then an extension (.sqlite, .sqlite-wal, .files...).
        */
        bool database_file(const std::string& file, const std::string& part)
        {
            size_t i = 0;
            while (i < file.size() && file[i] >= '0' && file[i] <= '9') ++i;
            if (i == 0 || i > 10 || part.empty()) return false;
            return file.size() > i + part.size() && file.compare(i, part.size(), part) == 0
                && file[i + part.size()] == '.';
        }

        void add_profile(std::vector<profile>& out, const std::string& browser, const std::string& folder,
            bool firefox)
        {
            for (const auto& p : out)
                if (p.folder == folder) return;
            profile p;
            p.browser = browser;
            p.folder = folder;
            p.firefox = firefox;
            out.push_back(p);
        }

        // The profiles of a browser of the Chromium family: the folder of its user data and the folders it holds.
        void chromium_profiles(std::vector<profile>& out, const std::string& browser, const std::string& root)
        {
            if (!dir_exists(root)) return;
            std::vector<std::string> candidates = { root };
            for (const auto& name : list_dir(root)) candidates.push_back(join_path(root, name));
            // The other profiles of Opera.
            const std::string side = join_path(root, "_side_profiles");
            for (const auto& name : list_dir(side)) candidates.push_back(join_path(side, name));
            for (const auto& c : candidates)
                if (dir_exists(join_path(c, "IndexedDB")) || dir_exists(join_path(c, "Service Worker")))
                    add_profile(out, browser, c, false);
        }

        /*
            The profiles of a browser of the Firefox family: the folders of its folder Profiles, and those its
            profiles.ini names, relative to its folder (IsRelative=1) or by a full path.
        */
        void firefox_profiles(std::vector<profile>& out, const std::string& browser, const std::string& root)
        {
            if (!dir_exists(root)) return;
            std::vector<std::string> candidates;
            const std::string profiles = join_path(root, "Profiles");
            for (const auto& name : list_dir(profiles)) candidates.push_back(join_path(profiles, name));
            std::string ini;
            if (read_file(join_path(root, "profiles.ini"), ini, 1u << 20))
            {
                bool section = false, relative = true;
                std::string path;
                auto flush = [&]() {
                    if (section && !path.empty())
                    {
#if defined(_WIN32)
                        const std::string native = replaced(path, '/', '\\');
#else
                        const std::string native = path;
#endif
                        candidates.push_back(relative ? join_path(root, native) : native);
                    }
                    path.clear();
                    relative = true;
                };
                size_t at = 0;
                while (at <= ini.size())
                {
                    size_t end = ini.find('\n', at);
                    if (end == std::string::npos) end = ini.size();
                    std::string line = ini.substr(at, end - at);
                    at = end + 1;
                    while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
                    if (!line.empty() && line[0] == '[')
                    {
                        flush();
                        section = starts_with(line, "[Profile");
                    }
                    else if (starts_with(line, "Path="))
                    {
                        path = line.substr(5);
                    }
                    else if (starts_with(line, "IsRelative="))
                    {
                        relative = line.substr(11) != "0";
                    }
                }
                flush();
            }
            for (const auto& c : candidates)
                if (dir_exists(join_path(c, "storage"))) add_profile(out, browser, c, true);
        }
    }

    const std::vector<std::string>& local_hosts()
    {
        static const std::vector<std::string> hosts = { "localhost", "127.0.0.1", "[::1]" };
        return hosts;
    }

    std::string chromium_identifier(const std::string& host, int port)
    {
        // The colons of an address IPv6 become "_" (storage/common/database/database_identifier.cc).
        return "https_" + replaced(host, ':', '_') + "_" + std::to_string(port == 443 ? 0 : port);
    }

    std::string origin_address(const std::string& host, int port)
    {
        return "https://" + host + (port == 443 ? std::string() : ":" + std::to_string(port)) + "/";
    }

    std::string firefox_folder(const std::string& host, int port)
    {
        // Firefox replaces the characters that a name of file cannot hold, ":" and "/", by "+".
        return "https+++" + replaced(host, ':', '+') + (port == 443 ? std::string() : "+" + std::to_string(port));
    }

    std::string firefox_database_part(const std::string& name)
    {
        for (char c : name)
        {
            const bool kept = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '-'
                || c == '.' || c == '_';
            if (!kept) return std::string();
        }
        // The characters from the start and from the end in turn (dom/indexedDB/ActorsParent.cpp).
        std::string out;
        size_t forward = 0, backward = name.size();
        while (forward < backward && out.size() < 21) out += out.size() % 2 ? name[--backward] : name[forward++];
        return out;
    }

    std::set<int> parse_ports(const std::string& text)
    {
        std::set<int> ports;
        size_t at = 0;
        while (at <= text.size())
        {
            size_t end = text.find(',', at);
            if (end == std::string::npos) end = text.size();
            std::string item = text.substr(at, end - at);
            at = end + 1;
            item.erase(0, item.find_first_not_of(' '));
            while (!item.empty() && item.back() == ' ') item.pop_back();
            if (!all_digits(item, 5)) continue;
            const int port = std::atoi(item.c_str());
            if (port >= 1 && port <= 65535) ports.insert(port);
        }
        return ports;
    }

    std::string add_port(const std::string& text, int port)
    {
        if (port < 1 || port > 65535 || parse_ports(text).count(port)) return text;
        return text.empty() ? std::to_string(port) : text + "," + std::to_string(port);
    }

    bool parse_firefox_folder(const std::string& name, std::string& host, int& port)
    {
        const std::string origin = name.substr(0, name.find('^'));
        const std::string scheme = "https+++";
        if (!starts_with(origin, scheme)) return false;
        const std::string rest = origin.substr(scheme.size());
        for (const auto& h : local_hosts())
        {
            const std::string folder_host = replaced(h, ':', '+');
            if (rest == folder_host)
            {
                host = h;
                port = 443;
                return true;
            }
            if (!starts_with(rest, folder_host + "+")) continue;
            const std::string digits = rest.substr(folder_host.size() + 1);
            if (!all_digits(digits, 5)) continue;
            const int p = std::atoi(digits.c_str());
            if (p < 1 || p > 65535) continue;
            host = h;
            port = p;
            return true;
        }
        return false;
    }

    std::set<int> indexed_ports(const std::string& index)
    {
        std::set<int> ports;
        for (const auto& h : local_hosts())
        {
            const std::string head = "https://" + h;
            size_t at = 0;
            while ((at = index.find(head, at)) != std::string::npos)
            {
                const size_t i = at + head.size();
                at = i;
                if (i < index.size() && index[i] == '/')
                {
                    ports.insert(443);
                    continue;
                }
                if (i >= index.size() || index[i] != ':') continue;
                size_t j = i + 1;
                while (j < index.size() && j - i <= 5 && index[j] >= '0' && index[j] <= '9') ++j;
                if (j >= index.size() || index[j] != '/' || j == i + 1) continue;
                const int port = std::atoi(index.substr(i + 1, j - i - 1).c_str());
                if (port >= 1 && port <= 65535) ports.insert(port);
            }
        }
        return ports;
    }

    std::vector<profile> find_profiles(const std::string& local_data, const std::string& roaming_data)
    {
        std::vector<profile> out;
        if (!local_data.empty())
            for (const auto& r : chromium_local) chromium_profiles(out, r.browser, root_of(local_data, r));
        if (!roaming_data.empty())
        {
            for (const auto& r : chromium_roaming) chromium_profiles(out, r.browser, root_of(roaming_data, r));
            for (const auto& r : firefox_roaming) firefox_profiles(out, r.browser, root_of(roaming_data, r));
        }
        return out;
    }

    std::set<int> marked_ports(const profile& p)
    {
        std::set<int> ports;
        if (!p.firefox)
        {
            const std::string caches = under(p.folder, { "Service Worker", "CacheStorage" });
            for (const auto& name : list_dir(caches))
            {
                std::string index;
                if (!read_file(under(caches, { name.c_str(), "index.txt" }), index, index_bytes)) continue;
                if (index.find(copy_name) == std::string::npos) continue;
                for (int port : indexed_ports(index)) ports.insert(port);
            }
            return ports;
        }
        const std::string part = firefox_database_part(database_name);
        const std::string copy_key = utf16le(copy_name);
        for (const char* repository : firefox_repositories)
        {
            const std::string dir = under(p.folder, { "storage", repository });
            for (const auto& name : list_dir(dir))
            {
                std::string host;
                int port = 0;
                if (!parse_firefox_folder(name, host, port) || ports.count(port)) continue;
                const std::string origin = join_path(dir, name);
                bool marked = false;
                for (const auto& file : list_dir(join_path(origin, "idb")))
                    marked = marked || database_file(file, part);
                std::string cache;
                if (!marked && read_file(under(origin, { "cache", "caches.sqlite" }), cache, cache_bytes))
                    marked = cache.find(copy_key) != std::string::npos || cache.find(copy_root) != std::string::npos;
                if (marked) ports.insert(port);
            }
        }
        return ports;
    }

    std::vector<std::string> find_storage(const profile& p, const std::set<int>& ports)
    {
        std::vector<std::string> out;
        if (ports.empty()) return out;
        if (!p.firefox)
        {
            std::vector<std::string> identifiers;
            std::set<std::string> hashes;
            for (const auto& h : local_hosts())
            {
                for (int port : ports)
                {
                    identifiers.push_back(chromium_identifier(h, port));
                    hashes.insert(sha1_hex(identifiers.back()));
                }
            }
            // The databases of the origins: <identifier>.indexeddb.leveldb, <identifier>.indexeddb.blob...
            const std::string databases = join_path(p.folder, "IndexedDB");
            for (const auto& name : list_dir(databases))
            {
                for (const auto& id : identifiers)
                {
                    if (name != id && !starts_with(name, id + ".")) continue;
                    out.push_back(join_path(databases, name));
                    break;
                }
            }
            // The cache storage of the origins, named by the digest of their identifier and named by their index.
            const std::string caches = under(p.folder, { "Service Worker", "CacheStorage" });
            for (const auto& name : list_dir(caches))
            {
                const std::string dir = join_path(caches, name);
                bool ours = hashes.count(name) != 0;
                std::string index;
                if (!ours && read_file(join_path(dir, "index.txt"), index, index_bytes))
                    for (int port : indexed_ports(index)) ours = ours || ports.count(port) != 0;
                if (ours) out.push_back(dir);
            }
            return out;
        }
        for (const char* repository : firefox_repositories)
        {
            const std::string dir = under(p.folder, { "storage", repository });
            for (const auto& name : list_dir(dir))
            {
                std::string host;
                int port = 0;
                if (parse_firefox_folder(name, host, port) && ports.count(port)) out.push_back(join_path(dir, name));
            }
        }
        return out;
    }

}
}
