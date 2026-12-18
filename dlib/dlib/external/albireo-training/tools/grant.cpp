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

#include <cctype>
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
#include <sys/stat.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/vfs.h>
#endif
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
        path or above it (0.2.0). The private key of the operator stays outside every repository. The folder of
        path is read with its links followed (0.12.0), as the tools in Python read it: a link to a folder of a
        repository counts as that folder. A folder that cannot be read counts as a repository.
    */
    bool inside_repository(const std::string& path)
    {
#if defined(_WIN32)
        wchar_t full[32768];
        const DWORD n = GetFullPathNameW(widen(path).c_str(), 32768, full, nullptr);
        if (n == 0 || n >= 32768)
            return true;
        const std::wstring whole(full, n);
        const size_t cut = whole.find_last_of(L"\\/");
        if (cut == std::wstring::npos)
            return true;
        const std::wstring parent = cut == 2 && whole[1] == L':' ? whole.substr(0, 3) : whole.substr(0, cut);
        const HANDLE h = CreateFileW(parent.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            nullptr, OPEN_EXISTING, FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        if (h == INVALID_HANDLE_VALUE)
            return true;
        wchar_t resolved[32768];
        const DWORD m = GetFinalPathNameByHandleW(h, resolved, 32768, FILE_NAME_NORMALIZED | VOLUME_NAME_DOS);
        CloseHandle(h);
        if (m == 0 || m >= 32768)
            return true;
        std::wstring real(resolved, m);
        if (real.compare(0, 8, L"\\\\?\\UNC\\") == 0)
            real = L"\\\\" + real.substr(8);
        else if (real.compare(0, 4, L"\\\\?\\") == 0)
            real = real.substr(4);
        std::string folder = narrow(real) + "\\" + narrow(whole.substr(cut + 1));
        const char separator = '\\';
#else
        char* here = ::realpath(".", nullptr);
        const std::string absolute = path.empty() || path[0] != '/' ? std::string(here ? here : ".") + "/" + path :
            path;
        std::free(here);
        const size_t cut = absolute.find_last_of('/');
        char* real = ::realpath(cut == 0 ? "/" : absolute.substr(0, cut).c_str(), nullptr);
        if (!real)
            return true;
        const std::string parent = real;
        std::free(real);
        std::string folder = (parent == "/" ? std::string() : parent) + "/" + absolute.substr(cut + 1);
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

#if !defined(_WIN32)
    /*
        Whether path, or the folder that would hold it, lies where the rights of a file do not keep it private
        (0.12.0): the folder of a drive letter under /mnt, which WSL mounts, or, under Linux, any file system that is
        not one of the local ones below (9p and virtiofs of WSL 2, the shares of SMB, NFS or of a virtual machine),
        or whose kind cannot be read.
    */
    bool on_windows_drive(const std::string& path)
    {
        std::string probe = path.empty() ? std::string(".") : path;
        struct stat st;
        while (::stat(probe.c_str(), &st) != 0)
        {
            const size_t cut = probe.find_last_of('/');
            if (cut == std::string::npos)
            {
                probe = ".";
                break;
            }
            probe = cut == 0 ? std::string("/") : probe.substr(0, cut);
        }
#if defined(__linux__)
        // ext2 to ext4, XFS, Btrfs, ZFS, F2FS, JFS, ReiserFS, NILFS, bcachefs, tmpfs, overlay and eCryptfs.
        static const unsigned long local[] = {0xEF53ul, 0x58465342ul, 0x9123683Eul, 0x2FC12FC1ul, 0xF2F52010ul,
            0x3153464Aul, 0x52654973ul, 0x3434ul, 0xCA451A4Eul, 0x01021994ul, 0x794C7630ul, 0xF15Ful};
        struct statfs fs;
        if (::statfs(probe.c_str(), &fs) != 0)
            return true;
        bool known = false;
        for (unsigned long kind : local)
            known = known || static_cast<unsigned long>(fs.f_type) == kind;
        if (!known)
            return true;
#endif
        char* real = ::realpath(probe.c_str(), nullptr);
        const std::string resolved = real ? real : probe;
        std::free(real);
        return resolved.size() >= 6 && resolved.compare(0, 5, "/mnt/") == 0 && std::isalpha(
            static_cast<unsigned char>(resolved[5])) && (resolved.size() == 6 || resolved[6] == '/');
    }
#endif

    /*
        Whether a private key at path is kept where only its account reads it (0.12.0): off the drives of Windows
        that WSL mounts, whose rights do not hold the mode of a file, owned by the account that signs, and with no
        right for the group or the others. Under Windows the file of keygen grants its account alone, and the
        rights of a key given otherwise are not checked.
    */
    bool kept_private(const std::string& path, std::string& why)
    {
#if defined(_WIN32)
        (void)path;
        (void)why;
        return true;
#else
        char* real = ::realpath(path.c_str(), nullptr);
        if (!real)
        {
            why = "cannot be read";
            return false;
        }
        const std::string resolved = real;
        std::free(real);
        if (on_windows_drive(resolved))
        {
            why = "lies on a drive of Windows or a shared file system, whose rights do not keep it private";
            return false;
        }
        struct stat st;
        if (::stat(resolved.c_str(), &st) != 0 || (st.st_mode & 077) != 0)
        {
            why = "can be read by other accounts (chmod 600 it)";
            return false;
        }
        if (st.st_uid != ::geteuid())
        {
            why = "belongs to another account";
            return false;
        }
        return true;
#endif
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
#if !defined(_WIN32)
            if (on_windows_drive(argv[2]))
            {
                std::cerr << argv[2] << " lies on a drive of Windows or a shared file system, whose rights do not "
                             "keep the private key private\n";
                return 1;
            }
#endif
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
            std::string why;
            if (!kept_private(argv[2], why))
            {
                std::cerr << argv[2] << " " << why << ": the private key of the operator stays where only its "
                             "account reads it\n";
                return 1;
            }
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
