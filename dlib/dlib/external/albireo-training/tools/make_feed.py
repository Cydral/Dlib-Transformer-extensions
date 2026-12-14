# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Writes the update feed of Albireo-Training for a new version.

    python3 make_feed.py <output feed.json> <version> <installer> [<notes.json>]

The installer is the albireo-training-setup.exe of the version, which must carry that version in its
version resource; the feed names it beside itself, in the folder of the publication, as
albireo-training-setup-<version>.exe, with its size and its SHA-256.  The feed also gives the first
version of Albireo the component needs and the level of the interface of Albireo it uses
(ALBIREO_TRAINING_MIN_ALBIREO and ALBIREO_TRAINING_INTEGRATION of common/version.h), the day of the
publication, which the website shows, and the time until which the installed copies take it
(expires, 365 days after it is written by default): a copy of the feed replayed afterwards is refused.

notes.json holds the release notes in the five languages of the component,
{"en": "...", "fr": "...", "de": "...", "it": "...", "es": "..."}; without it, the notes are those
of notes/<version>.json.  The window shows the notes of the language of the user, else the English
ones, and the website prints them on its downloads page.  Notes in another language, longer than
4096 bytes, with characters the component refuses or with an e-mail address are refused: the copies
of the component would ignore the feed, or the website would print the address.

The feed is then signed with albireo-sign (sign <private key> feed.json), and the feed, its signature
and the installer are published together on the website; publish_training.py runs these steps.
"""

import hashlib
import json
import os
import re
import struct
import sys
import time
from datetime import date

HERE = os.path.dirname(os.path.abspath(__file__))
COMPONENT = os.path.abspath(os.path.join(HERE, ".."))
VERSION_H = os.path.join(COMPONENT, "common", "version.h")
NOTES = os.path.join(COMPONENT, "notes")

# The languages of the window of the component, which its feed may hold notes in.
LANGUAGES = ("en", "fr", "de", "it", "es")
# The bounds of the reader of the feed in the component (core/feed.cpp).
NOTE_BYTES = 4096
FEED_BYTES = 1 << 16
# The installers the services take (max_installer_bytes of host/updater.cpp): an executable of Windows holds less.
INSTALLER_BYTES = (4 << 30) - 1
VALID_DAYS = 365


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def define(name, path=VERSION_H):
    """The text of the macro name of common/version.h, a string or a number."""
    with open(path, encoding="utf-8") as f:
        m = re.search(r'^#define %s +(?:"([^"]*)"|([0-9]+))\s*$' % re.escape(name), f.read(), re.M)
    if not m:
        raise RuntimeError("common/version.h does not define %s" % name)
    return m.group(1) if m.group(1) is not None else m.group(2)


def source_version():
    version = define("ALBIREO_TRAINING_VERSION")
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise RuntimeError("common/version.h names no version of the form 1.2.3")
    return version


def requirements():
    """The first version of Albireo the component needs and the level of its interface."""
    min_albireo = define("ALBIREO_TRAINING_MIN_ALBIREO")
    if not re.fullmatch(r"\d+(\.\d+){1,3}", min_albireo):
        raise RuntimeError("ALBIREO_TRAINING_MIN_ALBIREO of common/version.h is not a version")
    integration = int(define("ALBIREO_TRAINING_INTEGRATION"))
    if not 1 <= integration <= 1000:
        raise RuntimeError("ALBIREO_TRAINING_INTEGRATION of common/version.h is out of 1..1000")
    return min_albireo, integration


def installer_version(path):
    """The file version of a Windows program, "1.2.3", read from its version resource, or
    None for a file without one.  A feed must announce the version its installer installs:
    the copies would otherwise download it again after each installation."""
    with open(path, "rb") as f:
        head = f.read(4096)
        if len(head) < 64 or head[:2] != b"MZ":
            return None
        pe = struct.unpack_from("<I", head, 0x3C)[0]
        f.seek(pe)
        header = f.read(24 + 240)
        if len(header) < 24 or header[:4] != b"PE\0\0":
            return None
        sections, optional_size = struct.unpack_from("<H12xH", header, 6)
        optional = header[24:24 + optional_size]
        magic = struct.unpack_from("<H", optional, 0)[0]
        directories = 112 if magic == 0x20B else 96
        if len(optional) < directories + 24:
            return None
        resources_rva = struct.unpack_from("<I", optional, directories + 16)[0]
        if resources_rva == 0:
            return None
        f.seek(pe + 24 + optional_size)
        table = f.read(40 * sections)

        def offset_of(rva):
            for i in range(sections):
                size, address, raw_size, raw = struct.unpack_from("<4I", table, 40 * i + 8)
                if address <= rva < address + max(size, raw_size):
                    return rva - address + raw
            return None

        base = offset_of(resources_rva)
        if base is None:
            return None

        def entries(offset):
            f.seek(base + offset)
            named, ids = struct.unpack("<12xHH", f.read(16))
            return [struct.unpack("<II", f.read(8)) for _ in range(named + ids)]

        # The type RT_VERSION (16), then its first name and its first language.
        node = next((target for ident, target in entries(0) if ident == 16), None)
        for _ in range(2):
            if node is None or not node & 0x80000000:
                return None
            children = entries(node & 0x7FFFFFFF)
            node = children[0][1] if children else None
        if node is None or node & 0x80000000:
            return None
        f.seek(base + node)
        data_rva, data_size = struct.unpack("<II", f.read(8))
        start = offset_of(data_rva)
        if start is None:
            return None
        f.seek(start)
        data = f.read(min(data_size, 4096))
    at = data.find(struct.pack("<I", 0xFEEF04BD))
    if at < 0 or at + 16 > len(data):
        return None
    ms, ls = struct.unpack_from("<II", data, at + 8)
    return "%d.%d.%d" % (ms >> 16, ms & 0xFFFF, ls >> 16)


def check_installer(path, version):
    """Raises ValueError unless the installer path carries the version resource of version."""
    try:
        built = installer_version(path)
    except struct.error:
        built = None
    if built is None:
        raise ValueError("%s carries no version resource: it is not an installer of Albireo-Training" % path)
    if built != version:
        raise ValueError("%s installs version %s, not %s" % (path, built, version))


# An e-mail address, wherever a text holds one.
ADDRESS = re.compile(r"[\w.%+-]+@[\w-]+(?:\.[\w-]+)+")
# The characters the reader of the feed refuses in a text: the controls but the tab.
CONTROLS = re.compile("[\x00-\x08\x0a-\x1f\x7f-\x9f]")


def check_notes(notes):
    """Raises ValueError unless notes hold a text in each language of the component and in no
    other, which the reader of the feed takes and in which the website writes no address."""
    if not isinstance(notes, dict):
        raise ValueError("the notes are not texts by language")
    missing = [language for language in LANGUAGES if language not in notes]
    if missing:
        raise ValueError("the notes need a text in %s" % ", ".join(missing))
    for language in sorted(notes):
        if language not in LANGUAGES:
            raise ValueError("the notes of \"%s\" are in no language of the component (%s): its copies would "
                             "ignore the feed" % (language, ", ".join(LANGUAGES)))
        text = notes[language]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("the notes of \"%s\" are not a text" % language)
        if len(text.encode("utf-8")) > NOTE_BYTES:
            raise ValueError("the notes of \"%s\" are longer than %d bytes" % (language, NOTE_BYTES))
        if CONTROLS.search(text) or any(0xD800 <= ord(c) <= 0xDFFF for c in text):
            raise ValueError("the notes of \"%s\" hold a line end or another control character, which the copies "
                             "of the component refuse" % language)
        if ADDRESS.search(text):
            raise ValueError("the notes of \"%s\" hold an e-mail address, which the website would print in its "
                             "pages: name the contact page instead" % language)


def notes_path(version):
    return os.path.join(NOTES, "%s.json" % version)


def read_notes(path, version):
    """The notes of path, else those of notes/<version>.json.  Raises ValueError for notes that
    check_notes() refuses and RuntimeError when there are none."""
    path = path or notes_path(version)
    if not os.path.isfile(path):
        raise RuntimeError("no release notes at %s: write the notes of version %s in the five languages first" %
                           (path, version))
    with open(path, encoding="utf-8") as f:
        notes = json.load(f)
    check_notes(notes)
    return notes


def make_feed(version, installer, notes, size=None, sha256=None, valid_days=VALID_DAYS, now=None):
    """The feed announcing version, whose installer is the file installer, named beside the feed
    albireo-training-setup-<version>.exe.  size and sha256 spare reading the file again when the
    caller has them; now (seconds since 1970) dates the feed."""
    if not re.fullmatch(r"\d+\.\d+\.\d+", version):
        raise ValueError("the version must have the form 1.2.3")
    if not 1 <= valid_days <= 3650:
        raise ValueError("a feed holds from 1 to 3650 days")
    check_installer(installer, version)
    check_notes(notes)
    min_albireo, integration = requirements()
    now = int(time.time() if now is None else now)
    if size is None:
        size = os.path.getsize(installer)
    if not 1 <= size <= INSTALLER_BYTES:
        raise ValueError("the installer weighs %d bytes, beyond the %d the services take" % (size, INSTALLER_BYTES))
    stable = {
        "version": version,
        "date": date.fromtimestamp(now).isoformat(),
        "installer": {
            "file": "albireo-training-setup-%s.exe" % version,
            "size": size,
            "sha256": sha256 or sha256_of(installer),
        },
        "min_albireo": min_albireo,
        "integration": integration,
        "notes": {language: notes[language] for language in LANGUAGES},
    }
    feed = {"product": "albireo-training", "expires": now + valid_days * 86400, "channels": {"stable": stable}}
    if len(feed_bytes(feed)) > FEED_BYTES:
        raise ValueError("the feed is larger than the %d bytes its readers take" % FEED_BYTES)
    return feed


def feed_bytes(feed):
    return (json.dumps(feed, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def write_feed(output, feed, exclusive=False):
    """Writes the feed at output, a file created anew when exclusive (an entry there, a link included, refuses it)."""
    with open(output, "xb" if exclusive else "wb") as f:
        f.write(feed_bytes(feed))


def main():
    if len(sys.argv) not in (4, 5):
        print(__doc__)
        return 2
    output, version, installer = sys.argv[1:4]
    try:
        notes = read_notes(sys.argv[4] if len(sys.argv) == 5 else None, version)
        feed = make_feed(version, installer, notes)
    except (OSError, ValueError, RuntimeError) as e:
        print(e)
        return 2
    write_feed(output, feed)
    print("%s: version %s, installer of %d bytes" % (output, version, feed["channels"]["stable"]["installer"]["size"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
