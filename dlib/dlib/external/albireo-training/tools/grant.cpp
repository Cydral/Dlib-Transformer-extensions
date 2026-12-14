// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
/*
    albireo-training-grant: the grants of the operator of the relay, which let the master of an
    installation create sessions on the relay (core/grant.h).

        albireo-training-grant keygen <private key> <public key>
            Creates the key pair of the operator (ECDSA P-256) in two new PEM files: a file in place
            is never replaced, and only the account that runs the program reads the private key (on
            Windows, with SYSTEM and the administrators). The public key goes into the setting
            authority_keys of the relay, and may go into training_authority_public_key_pem
            (core/grant.cpp); the private key stays with the operator, off the website. A public key
            that cannot be written takes its private key away with it.

        albireo-training-grant issue <private key> <installation> <relay> 
                                     [--sessions 4] [--days 365] [--name <text>]
            Prints the grant of the installation (the identifier the relay gave it, which the status
            of the service of the component gives) for the relay named (the host of its address,
            cydral-technology.eu), which the administrator of the master gives to the service with the
            settings of the relay.

        albireo-training-grant show <grant>
            Prints what a grant holds, its signature unchecked.

        albireo-training-grant verify <grant> <public key>
            Checks the signature of a grant.

        albireo-training-grant infrastructure <fingerprint>
            Prints what the fingerprint of the identity of a master derives (core/keys.h): the lookup
            under which the relay lists the sessions of its infrastructure and the hash of the key that
            writes a subscription to them. A relay whose setting masters names this fingerprint creates
            the sessions of this infrastructure alone.
*/

#include <cerrno>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <string>

#include "../../albireo/common/platform.h"
#include "../core/grant.h"
#include "../core/keys.h"
#include "../core/schema.h"

#if defined(_WIN32)
#include <windows.h>
#include <sddl.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

using namespace albireo;
using namespace albireo::training;

namespace
{
    int usage()
    {
        std::cerr << "usage: albireo-training-grant keygen <private key> <public key>\n"
                     "       albireo-training-grant issue <private key> <installation> <relay> \n"
                     "                                    [--sessions 4] [--days 365] [--name <text>]\n"
                     "       albireo-training-grant show <grant>\n"
                     "       albireo-training-grant verify <grant> <public key>\n"
                     "       albireo-training-grant infrastructure <fingerprint>\n";
        return 2;
    }

    // Writes a new file that only the account that runs the program reads; a file in place is kept.
    bool write_new(const std::string& path, const std::string& data, bool secret)
    {
        if (file_exists(path))
        {
            std::cerr << path << " exists already: it is kept\n";
            return false;
        }
#if defined(_WIN32)
        // The private key: its owner, SYSTEM and the administrators; the public key: the permissions of its folder.
        SECURITY_ATTRIBUTES sa = {sizeof(sa), nullptr, FALSE};
        PSECURITY_DESCRIPTOR sd = nullptr;
        if (secret)
        {
            if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;FA;;;OW)(A;;FA;;;SY)(A;;FA;;;BA)",
                    SDDL_REVISION_1, &sd, nullptr))
                return false;
            sa.lpSecurityDescriptor = sd;
        }
        HANDLE h = CreateFileW(widen(path).c_str(), GENERIC_WRITE, 0, secret ? &sa : nullptr, CREATE_NEW,
            FILE_ATTRIBUTE_NORMAL, nullptr);
        if (sd) LocalFree(sd);
        if (h == INVALID_HANDLE_VALUE) return false;
        DWORD written = 0;
        const bool ok = WriteFile(h, data.data(), static_cast<DWORD>(data.size()), &written, nullptr) &&
            written == data.size() && FlushFileBuffers(h);
        const bool closed = CloseHandle(h) != 0;
#else
        const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, secret ? 0600 : 0644);
        if (fd < 0) return false;
        size_t done = 0;
        while (done < data.size())
        {
            const ssize_t w = ::write(fd, data.data() + done, data.size() - done);
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) break;
            done += static_cast<size_t>(w);
        }
        const bool ok = done == data.size() && fsync(fd) == 0;
        const bool closed = ::close(fd) == 0;
#endif
        if (ok && closed) return true;
        remove_file(path);
        return false;
    }

    /*
        Whether path lies in a repository of git: a folder .git, or the file .git of a worktree, in the folder of
        path or above it (0.2.0). The private key of the operator stays outside every repository.
    */
    bool inside_repository(const std::string& path)
    {
#if defined(_WIN32)
        wchar_t full[32768];
        const DWORD n = GetFullPathNameW(widen(path).c_str(), 32768, full, nullptr);
        if (n == 0 || n >= 32768)
            return true;
        std::string folder = narrow(full);
        const char separator = '\\';
#else
        char* real = ::realpath(".", nullptr);
        std::string folder = path.empty() || path[0] != '/' ? std::string(real ? real : ".") + "/" + path : path;
        std::free(real);
        const char separator = '/';
#endif
        for (;;)
        {
            const size_t at = folder.find_last_of(separator == '/' ? "/" : "\\/");
            if (at == std::string::npos)
                return false;
            folder.erase(at);
            const std::string git = (folder.empty() ? std::string(1, separator) : folder) + separator + ".git";
            if (file_exists(git) || dir_exists(git))
                return true;
            if (folder.empty() || (folder.size() == 2 && folder[1] == ':'))
                return false;
        }
    }

    // Overwrites a private key held in memory once it has served.
    void wipe(std::string& s)
    {
        volatile char* p = s.empty() ? nullptr : &s[0];
        for (size_t i = 0; i < s.size(); ++i) p[i] = 0;
        s.clear();
    }

    std::string read_text(const std::string& path)
    {
        std::string out;
        if (!read_file(path, out, 1 << 16)) throw std::runtime_error("cannot read " + path);
        return out;
    }
}

int main(int argc, char** argv)
{
    if (argc < 2) return usage();
    const std::string action = argv[1];
    try
    {
        if (action == "keygen" && argc == 4)
        {
            if (inside_repository(argv[2]))
            {
                std::cerr << argv[2] << " lies in a repository of git: the private key stays outside every "
                             "repository\n";
                return 1;
            }
            const key_pair k = key_pair::generate();
            if (file_exists(argv[3]))
            {
                std::cerr << argv[3] << " exists already: it is kept\n";
                return 1;
            }
            std::string secret = k.private_pem();
            const bool written = write_new(argv[2], secret, true);
            wipe(secret);
            if (!written)
            {
                std::cerr << "cannot write " << argv[2] << "\n";
                return 1;
            }
            if (!write_new(argv[3], k.public_pem(), false))
            {
                // A private key without its public key would sign grants that no relay could check.
                remove_file(argv[2]);
                std::cerr << "cannot write " << argv[3] << ": the private key is taken away\n";
                return 1;
            }
            std::cout << "the key pair of the operator is written; its public key goes into authority_keys\n";
            return 0;
        }
        if (action == "issue" && argc >= 5)
        {
            relay_grant g;
            g.installation = argv[3];
            g.relay = argv[4];
            g.sessions = 4;
            long long days = 365;
            for (int i = 5; i + 1 < argc; i += 2)
            {
                const std::string option = argv[i], value = argv[i + 1];
                if (option == "--sessions") g.sessions = std::atoll(value.c_str());
                else if (option == "--days") days = std::atoll(value.c_str());
                else if (option == "--name") g.name = value;
                else return usage();
            }
            if ((argc - 5) % 2 != 0) return usage();
            if (days < 1 || days > 400)
            {
                std::cerr << "a grant lasts 1 to 400 days\n";
                return 2;
            }
            g.issued = static_cast<long long>(std::time(nullptr));
            g.expires = g.issued + days * 86400;
            g.id = to_hex(random_bytes(16));
            std::string secret = read_text(argv[2]);
            std::string grant;
            try
            {
                grant = issue_grant(g, secret);
            }
            catch (...)
            {
                wipe(secret);
                throw;
            }
            wipe(secret);
            std::cout << grant << "\n";
            return 0;
        }
        if (action == "show" && argc == 3)
        {
            const relay_grant g = read_grant(argv[2]);
            std::cout << g.to_json().dump_formatted(2) << "\n";
            return 0;
        }
        if (action == "verify" && argc == 4)
        {
            const bool ok = grant_signed_by(argv[2], read_text(argv[3]));
            std::cout << (ok ? "the grant is signed by this key\n" : "the grant is not signed by this key\n");
            return ok ? 0 : 1;
        }
        if (action == "infrastructure" && argc == 3)
        {
            const infrastructure_keys k = derive_infrastructure_keys(argv[2]);
            std::cout << "lookup " << k.lookup_id << "\njoin " << to_hex(sha256(k.join_key)) << "\n";
            return 0;
        }
    }
    catch (const std::exception& e)
    {
        std::cerr << e.what() << "\n";
        return 1;
    }
    return usage();
}
