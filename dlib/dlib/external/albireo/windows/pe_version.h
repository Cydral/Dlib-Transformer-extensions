// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
#ifndef ALBIREO_WINDOWS_PE_VERSION_H_
#define ALBIREO_WINDOWS_PE_VERSION_H_

#include <cstddef>
#include <cstdint>
#include <string>

namespace albireo
{

    namespace pe_detail
    {
        inline bool read16(const std::string& b, size_t at, uint32_t& v)
        {
            if (at > b.size() || b.size() - at < 2) return false;
            v = static_cast<uint32_t>(static_cast<unsigned char>(b[at]))
                | (static_cast<uint32_t>(static_cast<unsigned char>(b[at + 1])) << 8);
            return true;
        }

        inline bool read32(const std::string& b, size_t at, uint32_t& v)
        {
            uint32_t low = 0, high = 0;
            if (!read16(b, at, low) || !read16(b, at + 2, high)) return false;
            v = low | (high << 16);
            return true;
        }
    }

    /*!
        ensures
            - Returns the file version of a Windows program whose bytes are given, "major.minor.patch",
              read from the fixed part of its version resource (VS_FIXEDFILEINFO): the resource
              directory of the program, its entry RT_VERSION, the first name and the first
              language of that entry.  Returns an empty string when the bytes hold no such
              resource; every offset is checked against the size of the bytes.
            - The loader of Windows gives a running program the resources of its own image for
              the path it started from, also once an update has put another program at that
              path (LoadLibraryEx with LOAD_LIBRARY_AS_DATAFILE finds the module loaded): the
              bytes of the file tell what lies on disk.
    !*/
    inline std::string pe_file_version(const std::string& b)
    {
        using pe_detail::read16;
        using pe_detail::read32;
        if (b.size() < 64 || b[0] != 'M' || b[1] != 'Z') return std::string();
        uint32_t pe = 0;
        if (!read32(b, 0x3c, pe) || pe > b.size() || b.size() - pe < 24
            || b.compare(pe, 4, std::string("PE\0\0", 4)) != 0)
            return std::string();
        uint32_t sections = 0, optional_size = 0, magic = 0;
        if (!read16(b, pe + 6, sections) || !read16(b, pe + 20, optional_size)) return std::string();
        const size_t optional = pe + 24;
        if (!read16(b, optional, magic)) return std::string();
        // The data directories follow the fields of PE32 (96 bytes) or of PE32+ (112 bytes); the resources come third.
        const size_t directories = magic == 0x10b ? 96 : magic == 0x20b ? 112 : 0;
        uint32_t count = 0, resources = 0;
        if (directories == 0 || !read32(b, optional + directories - 4, count) || count < 3
            || !read32(b, optional + directories + 16, resources) || resources == 0)
            return std::string();
        const size_t table = optional + optional_size;
        // The offset in the file of an address of the image, within the bytes of its section.
        auto offset_of = [&](uint32_t rva, size_t& at) {
            for (uint32_t i = 0; i < sections && i < 96; ++i)
            {
                const size_t h = table + 40 * static_cast<size_t>(i);
                uint32_t virtual_size = 0, address = 0, raw_size = 0, raw = 0;
                if (!read32(b, h + 8, virtual_size) || !read32(b, h + 12, address) || !read32(b, h + 16, raw_size)
                    || !read32(b, h + 20, raw))
                    return false;
                const uint32_t span = virtual_size > raw_size ? virtual_size : raw_size;
                if (rva < address || rva - address >= span) continue;
                if (rva - address >= raw_size) return false;
                at = static_cast<size_t>(raw) + (rva - address);
                return at < b.size();
            }
            return false;
        };
        size_t root = 0;
        if (!offset_of(resources, root)) return std::string();
        // The entry of the resource directory at dir whose identifier is id, or its first entry for id < 0.
        auto entry = [&](size_t dir, long id, uint32_t& target) {
            uint32_t named = 0, numbered = 0;
            if (!read16(b, dir + 12, named) || !read16(b, dir + 14, numbered)) return false;
            for (uint32_t i = 0; i < named + numbered && i < 4096; ++i)
            {
                uint32_t name = 0, data = 0;
                const size_t e = dir + 16 + 8 * static_cast<size_t>(i);
                if (!read32(b, e, name) || !read32(b, e + 4, data)) return false;
                if (id >= 0 && ((name & 0x80000000u) != 0 || name != static_cast<uint32_t>(id))) continue;
                target = data;
                return true;
            }
            return false;
        };
        // RT_VERSION (16), then its first name and its first language: two directories, then the data.
        uint32_t level = 0;
        if (!entry(root, 16, level) || !(level & 0x80000000u)) return std::string();
        if (!entry(root + (level & 0x7fffffffu), -1, level) || !(level & 0x80000000u)) return std::string();
        if (!entry(root + (level & 0x7fffffffu), -1, level) || (level & 0x80000000u)) return std::string();
        uint32_t data_rva = 0, data_size = 0;
        size_t data = 0;
        if (!read32(b, root + level, data_rva) || !read32(b, root + level + 4, data_size) || !offset_of(data_rva, data))
            return std::string();
        const size_t end = data + (data_size < b.size() - data ? data_size : b.size() - data);
        // The fixed part follows the key of the resource on a boundary of 4 bytes: its signature, then its fields.
        for (size_t at = data; at + 52 <= end; at += 4)
        {
            uint32_t signature = 0, ms = 0, ls = 0;
            if (!read32(b, at, signature) || signature != 0xFEEF04BDu) continue;
            if (!read32(b, at + 8, ms) || !read32(b, at + 12, ls)) return std::string();
            return std::to_string(ms >> 16) + "." + std::to_string(ms & 0xffffu) + "." + std::to_string(ls >> 16);
        }
        return std::string();
    }

}

#endif // ALBIREO_WINDOWS_PE_VERSION_H_
