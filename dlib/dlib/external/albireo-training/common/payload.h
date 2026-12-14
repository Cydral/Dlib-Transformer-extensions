// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_TRAINING_COMMON_PAYLOAD_H_
#define ALBIREO_TRAINING_COMMON_PAYLOAD_H_

#include <string>

/*
    The names of the files the installer carries in its payload and lists in training-files.json, which its
    uninstallation removes: paths relative to the folder of the programs, their parts separated by "/", since
    the page of the window and the licenses travel in subfolders (web/, web/css/, licenses/). Portable, so that
    the rule is tested on every system.
*/

namespace albireo
{
namespace training
{
    /*!
        ensures
            - Returns true when name may be written under the folder of the programs and nowhere else: within 200
              characters, made of parts separated by "/", each of letters, digits, ".", "_" and "-", neither
              starting nor ending with a dot (which excludes "." and ".."), and none named as a device of Windows
              (CON, PRN, AUX, NUL, COM1 to COM9, LPT1 to LPT9, with or without an extension).
    !*/
    inline bool payload_name(const std::string& name)
    {
        if (name.empty() || name.size() > 200)
            return false;
        size_t start = 0;
        for (;;)
        {
            const size_t end = name.find('/', start);
            const std::string part = name.substr(start, end == std::string::npos ? std::string::npos : end - start);
            if (part.empty() || part[0] == '.' || part[part.size() - 1] == '.')
                return false;
            for (const char c : part)
                if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '.' ||
                        c == '_' || c == '-'))
                    return false;
            // The name before its first dot, in capitals: a device of Windows answers to it in every folder.
            std::string base = part.substr(0, part.find('.'));
            for (char& c : base)
                if (c >= 'a' && c <= 'z') c = static_cast<char>(c - 'a' + 'A');
            if (base == "CON" || base == "PRN" || base == "AUX" || base == "NUL")
                return false;
            if (base.size() == 4 && (base.compare(0, 3, "COM") == 0 || base.compare(0, 3, "LPT") == 0) &&
                    base[3] >= '1' && base[3] <= '9')
                return false;
            if (end == std::string::npos)
                return true;
            start = end + 1;
        }
    }

    // The name of the payload as Windows writes it: "\" between its parts.
    inline std::string payload_windows_path(const std::string& name)
    {
        std::string out = name;
        for (char& c : out)
            if (c == '/') c = '\\';
        return out;
    }
}
}

#endif // ALBIREO_TRAINING_COMMON_PAYLOAD_H_
