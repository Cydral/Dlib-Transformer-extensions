# Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Checks check_imports.py on programs of Windows that this test writes in a scratch folder, with a folder of the
libraries of Windows of its own:
    python3 test_check_imports.py
A program whose libraries lie beside it or among the libraries of Windows passes; a library absent from both, a
library its folder holds in another subfolder only, and a runtime that only the libraries of Windows hold fail; a
missing library loaded at its first call warns, and fails with --strict; programs of 32 and 64 bits, delayed imports
given by addresses of the image, and a program cut short are read as they are.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "check_imports.py")
failures = 0


def check(ok, what):
    global failures
    print("%s %s" % ("ok  " if ok else "FAIL", what))
    if not ok:
        failures += 1


def program(imports, delayed=(), bits=64, image_addresses=False):
    """
    The bytes of a program of Windows reduced to what check_imports.py reads: its headers, the directories of its
    imports and of its delayed imports, and one section that holds their descriptors and the names of the libraries.
    """
    rva, raw = 0x1000, 0x200
    image_base = 0x140000000 if bits == 64 else 0x400000
    delay_at = 20 * (len(imports) + 1)
    names_at = delay_at + 32 * (len(delayed) + 1)
    body = bytearray(names_at)
    names = bytearray()

    def name(text):
        at = rva + names_at + len(names)
        names.extend(text.encode("ascii") + b"\0")
        return at

    for i, library in enumerate(imports):
        struct.pack_into("<IIIII", body, 20 * i, 0, 0, 0, name(library), 0)
    for i, library in enumerate(delayed):
        at = name(library)
        struct.pack_into("<IIIIIIII", body, delay_at + 32 * i, 0 if image_addresses else 1,
                         at + image_base if image_addresses else at, 0, 0, 0, 0, 0, 0)
    section = bytes(body) + bytes(names)
    size = (len(section) + raw - 1) // raw * raw
    section += b"\0" * (size - len(section))
    optional_size = 240 if bits == 64 else 224
    head = bytearray(raw)
    head[0:2] = b"MZ"
    struct.pack_into("<I", head, 0x3C, 0x40)
    head[0x40:0x44] = b"PE\0\0"
    struct.pack_into("<HHIIIHH", head, 0x44, 0x8664 if bits == 64 else 0x14C, 1, 0, 0, 0, optional_size, 0x22)
    optional = 0x58
    struct.pack_into("<H", head, optional, 0x20B if bits == 64 else 0x10B)
    if bits == 64:
        struct.pack_into("<Q", head, optional + 24, image_base)
        directories = optional + 112
    else:
        struct.pack_into("<I", head, optional + 28, image_base)
        directories = optional + 96
    struct.pack_into("<I", head, directories - 4, 16)
    if imports:
        struct.pack_into("<II", head, directories + 8, rva, 20 * (len(imports) + 1))
    if delayed:
        struct.pack_into("<II", head, directories + 8 * 13, rva + delay_at, 32 * (len(delayed) + 1))
    struct.pack_into("<8sIIIIIIHHI", head, optional + optional_size, b".idata", len(section), rva, size, raw, 0, 0,
                     0, 0, 0xC0000040)
    return bytes(head) + section


def run(folder, system, *more):
    done = subprocess.run([sys.executable, TOOL, folder, "--system", system] + list(more), stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, universal_newlines=True)
    return done.returncode, done.stdout


def main():
    work = tempfile.mkdtemp(prefix="test_check_imports-")
    try:
        system = os.path.join(work, "System32")
        tree = os.path.join(work, "bin")
        os.makedirs(system)
        os.makedirs(os.path.join(tree, "window"))
        for library in ["kernel32.dll", "user32.dll", "msvcp140.dll", "vcruntime140.dll"]:
            open(os.path.join(system, library), "wb").close()

        def write(path, data):
            with open(os.path.join(tree, path), "wb") as f:
                f.write(data)

        write("albireo-training.exe", program(["KERNEL32.dll", "api-ms-win-crt-runtime-l1-1-0.dll", "ext-ms-win-x.dll",
                                               "helper.dll"]))
        write("helper.dll", program(["kernel32.dll"], bits=32))
        write("window/AlbireoTraining.exe", program(["USER32.dll", "Microsoft.UI.Xaml.dll", "VCRUNTIME140.dll"]))
        write("window/Microsoft.UI.Xaml.dll", program(["kernel32.dll"]))
        write("window/VCRUNTIME140.dll", program(["kernel32.dll"]))
        code, out = run(tree, system)
        check(code == 0 and "PASSED: 5 program(s)" in out,
              "the libraries beside each program, of Windows and of its sets of interface are carried")

        write("window/AlbireoTraining.exe", program(["USER32.dll", "Microsoft.UI.Xaml.dll", "MSVCP140.dll"]))
        code, out = run(tree, system)
        check(code == 1 and "window/AlbireoTraining.exe: import MSVCP140.dll, a runtime" in out.replace("\\", "/"),
              "a runtime that only the libraries of Windows of this computer hold is not carried")

        write("window/AlbireoTraining.exe", program(["USER32.dll", "Microsoft.UI.Xaml.dll", "helper.dll"]))
        code, out = run(tree, system)
        check(code == 1 and "import helper.dll, absent from its folder and from the libraries" in out,
              "a library that another folder of the tree holds is not beside the program")

        write("window/AlbireoTraining.exe", program(["USER32.dll"], delayed=["missing.dll"]))
        code, out = run(tree, system)
        check(code == 0 and "warn" in out and "delayed import missing.dll" in out and "1 warning(s)" in out,
              "a missing library loaded at its first call warns")
        code, out = run(tree, system, "--strict")
        check(code == 1 and "FAIL" in out and "delayed import missing.dll" in out, "and fails with --strict")

        write("window/AlbireoTraining.exe", program(["USER32.dll"], delayed=["user32.dll", "cudart64_12.dll"], bits=32,
                                                    image_addresses=True))
        code, out = run(tree, system)
        check(code == 0 and "delayed import cudart64_12.dll, a runtime" in out and "user32" not in out.lower().split(
            "passed")[0], "delayed imports given by addresses of the image are read, in a program of 32 bits")

        write("window/AlbireoTraining.exe", program(["USER32.dll"])[:300])
        code, out = run(tree, system)
        check(code == 2 and "cannot be read" in out, "a program cut short is named and stops the check")

        code, out = run(os.path.join(work, "nowhere"), system)
        check(code == 2, "a folder that does not exist is a usage error")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print("%s: %d failure(s)" % ("FAILED" if failures else "PASSED", failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
