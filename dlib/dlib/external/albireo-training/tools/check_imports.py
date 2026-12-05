# Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Checks that a folder of programs for Windows carries every library its programs load, so that the folder the
installer copies runs on a computer that holds nothing else of the component:
    python3 check_imports.py <folder> [--system <folder of the libraries of Windows>] [--strict]
Every program and library of the folder and of its subfolders (.exe, .dll) is read: each library its table of
imports names must lie in the same folder as it, or be a library of Windows, a set of the interface of Windows
(api-ms-*, ext-ms-*) or a library of the folder of the libraries of Windows (System32). The runtimes that Windows
does not bring by itself (the C++ runtime of Visual Studio and of MinGW, CUDA and its libraries, the Windows App SDK,
OpenVINO, the ONNX Runtime) count as carried only beside their program, even when the computer that runs the check
holds them in System32, which an installation of another program put there. A library a program loads at its first
call only (its table of delayed imports) that is missing is a warning, an error with --strict.

The folder of the libraries of Windows is System32 under Windows, /mnt/c/Windows/System32 under WSL, or the folder
given; a Python of 32 bits under Windows reads it through Sysnative, which Windows does not redirect. Exits with 0
when every library is carried, 1 otherwise, 2 when the folder or a program cannot be read. The linker of Visual
Studio writes the directory of the delayed imports; GNU ld writes none for the libraries that dlltool makes, so that
the delayed imports of a build of MinGW are not read.

The check follows the layout of the component, where each program lies beside the libraries it loads, those
libraries beside their own (the window of WinUI 3 and its runtime in one folder): Windows looks for the libraries
of a library in the folder of the program first, which is the folder of the library here. The libraries of the
drivers that System32 of the computer holds (OpenCL, Vulkan, CUDA) count as libraries of Windows.
"""
import fnmatch
import os
import struct
import sys

# The runtimes a program carries beside it: Windows holds none of them by itself.
CARRIED = ["vcruntime140*.dll", "msvcp140*.dll", "concrt140*.dll", "vccorlib140*.dll", "vcomp140*.dll",
           "mfc140*.dll", "ucrtbased.dll", "libstdc++-*.dll", "libgcc_s_*.dll", "libwinpthread-*.dll",
           "libgomp-*.dll", "cudart64_*.dll", "cublas64_*.dll", "cublaslt64_*.dll", "cudnn*.dll", "curand64_*.dll",
           "cusolver64_*.dll", "cusparse64_*.dll", "cufft64_*.dll", "nvrtc64_*.dll", "nvrtc-builtins64_*.dll",
           "nvjitlink*.dll", "microsoft.windowsappruntime*.dll", "microsoft.ui.xaml*.dll", "dwritecore.dll",
           "mrm.dll", "webview2loader.dll", "microsoft.web.webview2.core.dll", "openvino*.dll", "tbb*.dll",
           "onnxruntime*.dll"]


class pe_error(Exception):
    pass


def imports_of(data):
    """
    The libraries a program names: (direct, delayed), two lists of names as the program writes them, read from the
    import directory (1) and the delay-import directory (13) of its optional header, every offset checked against
    the size of its bytes.
    """
    def u16(at):
        if at < 0 or at + 2 > len(data):
            raise pe_error("truncated")
        return struct.unpack_from("<H", data, at)[0]

    def u32(at):
        if at < 0 or at + 4 > len(data):
            raise pe_error("truncated")
        return struct.unpack_from("<I", data, at)[0]

    def u64(at):
        if at < 0 or at + 8 > len(data):
            raise pe_error("truncated")
        return struct.unpack_from("<Q", data, at)[0]

    if len(data) < 64 or data[:2] != b"MZ":
        raise pe_error("not a program of Windows")
    pe = u32(0x3C)
    if data[pe:pe + 4] != b"PE\0\0":
        raise pe_error("no signature PE")
    sections = u16(pe + 6)
    optional_size = u16(pe + 20)
    optional = pe + 24
    magic = u16(optional)
    if magic == 0x10B:
        directories, image_base = optional + 96, u32(optional + 28)
    elif magic == 0x20B:
        directories, image_base = optional + 112, u64(optional + 24)
    else:
        raise pe_error("unknown optional header")
    count = u32(directories - 4)
    table = optional + optional_size

    def offset(rva):
        for i in range(min(sections, 96)):
            h = table + 40 * i
            virtual_size, address, raw_size, raw = u32(h + 8), u32(h + 12), u32(h + 16), u32(h + 20)
            if address <= rva < address + max(virtual_size, raw_size):
                if rva - address >= raw_size:
                    raise pe_error("an address outside the bytes of its section")
                return raw + rva - address
        raise pe_error("an address outside the sections")

    def name_at(rva):
        at = offset(rva)
        end = data.find(b"\0", at, at + 512)
        if end < 0:
            raise pe_error("a name without end")
        return data[at:end].decode("ascii", "replace")

    def directory(index):
        if index >= count:
            return 0, 0
        return u32(directories + 8 * index), u32(directories + 8 * index + 4)

    direct, delayed = [], []
    rva, size = directory(1)
    if rva and size:
        at = offset(rva)
        for i in range(4096):
            d = at + 20 * i
            if not any(data[d:d + 20]):
                break
            direct.append(name_at(u32(d + 12)))
    rva, size = directory(13)
    if rva and size:
        at = offset(rva)
        for i in range(4096):
            d = at + 32 * i
            if not any(data[d:d + 32]):
                break
            attributes, name = u32(d), u32(d + 4)
            # The first form of the descriptors gives addresses of the image, not relative ones.
            delayed.append(name_at(name if attributes & 1 else name - image_base))
    return direct, delayed


def default_system():
    if os.name == "nt":
        root = os.environ.get("SystemRoot", r"C:\Windows")
        # A Python of 32 bits sees SysWOW64 under the name System32; Sysnative names the System32 of 64 bits.
        native = os.path.join(root, "Sysnative")
        return native if os.path.isdir(native) else os.path.join(root, "System32")
    if os.path.isdir("/mnt/c/Windows/System32"):
        return "/mnt/c/Windows/System32"
    return None


def main(argv):
    args = [a for a in argv[1:] if a != "--strict"]
    strict = "--strict" in argv[1:]
    system = None
    if "--system" in args:
        at = args.index("--system")
        if at + 1 >= len(args):
            print("usage: check_imports.py <folder> [--system <folder>] [--strict]")
            return 2
        system = args[at + 1]
        del args[at:at + 2]
    if len(args) != 1 or not os.path.isdir(args[0]):
        print("usage: check_imports.py <folder> [--system <folder>] [--strict]")
        return 2
    root = args[0]
    system = system or default_system()
    if not system or not os.path.isdir(system):
        print("the folder of the libraries of Windows is not found: give it with --system")
        return 2
    windows = set(n.lower() for n in os.listdir(system))
    errors = warnings = modules = 0
    unreadable = False
    for folder, subfolders, files in os.walk(root):
        subfolders.sort()
        beside = set(n.lower() for n in files)
        for name in sorted(files):
            if not name.lower().endswith((".exe", ".dll")):
                continue
            path = os.path.join(folder, name)
            shown = os.path.relpath(path, root)
            try:
                with open(path, "rb") as f:
                    direct, delayed = imports_of(f.read())
            except (OSError, pe_error) as e:
                print("FAIL %s cannot be read: %s" % (shown, e))
                unreadable = True
                continue
            modules += 1
            for library, late in [(n, False) for n in direct] + [(n, True) for n in delayed]:
                lower = library.lower()
                if lower in beside:
                    continue
                carried = any(fnmatch.fnmatchcase(lower, p) for p in CARRIED)
                if not carried and (lower.startswith(("api-ms-", "ext-ms-")) or lower in windows):
                    continue
                why = ("a runtime that Windows does not bring, absent from its folder" if carried
                       else "absent from its folder and from the libraries of Windows")
                kind = "delayed import" if late else "import"
                if late and not strict:
                    warnings += 1
                    print("warn %s: %s %s, %s (loaded at its first call only)" % (shown, kind, library, why))
                else:
                    errors += 1
                    print("FAIL %s: %s %s, %s" % (shown, kind, library, why))
    print("%s: %d program(s) and library(ies) read, %d missing import(s), %d warning(s)" %
          ("FAILED" if errors or unreadable else "PASSED", modules, errors, warnings))
    return 2 if unreadable else 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
