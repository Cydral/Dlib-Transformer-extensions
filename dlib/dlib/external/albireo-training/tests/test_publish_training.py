# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Tests of tools/publish_training.py and tools/make_feed.py on one computer.  The chain of the website
is a script that records what it is asked and copies the files of the publication, which it takes in
its own folder, into another one, which a local server plays as the hosting; the installer is a
program made here, that carries nothing but its version resource.

    python3 test_publish_training.py <albireo-sign>
"""
import functools
import http.server
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TOOLS = os.path.abspath(os.path.join(HERE, "..", "tools"))
sys.path.insert(0, TOOLS)

import make_feed  # noqa: E402
import publish_training  # noqa: E402

FAILED = []


def check(condition, what):
    if not condition:
        FAILED.append(what)
        print("FAILED: %s" % what)


def program_with_version(version):
    """The bytes of a Windows program that holds nothing but the version resource of version."""
    major, minor, patch = (int(part) for part in version.split("."))
    fixed = struct.pack("<13I", 0xFEEF04BD, 0x00010000, (major << 16) | minor, patch << 16,
                        (major << 16) | minor, patch << 16, 0x3F, 0, 0x40004, 1, 0, 0, 0)
    info = struct.pack("<HHH", 92, len(fixed), 0) + "VS_VERSION_INFO\0".encode("utf-16-le") + b"\0\0" + fixed
    rva, raw = 0x1000, 0x200

    def directory(ident, target):
        return struct.pack("<IIHHHH", 0, 0, 0, 0, 0, 1) + struct.pack("<II", ident, target)

    # The type, its name and its language, 24 bytes each, then the entry of the data and the data.
    section = (directory(16, 0x80000000 | 24) + directory(1, 0x80000000 | 48) + directory(0x409, 72) +
               struct.pack("<IIII", rva + 88, len(info), 0, 0) + info)
    section += b"\0" * (-len(section) % 0x200)
    pe = 0x80
    dos = b"MZ" + b"\0" * 0x3A + struct.pack("<I", pe) + b"\0" * (pe - 0x40)
    coff = b"PE\0\0" + struct.pack("<HHIIIHH", 0x8664, 1, 0, 0, 0, 240, 0x22)
    optional = bytearray(240)
    struct.pack_into("<H", optional, 0, 0x20B)
    struct.pack_into("<II", optional, 112 + 16, rva, len(section))
    table = b".rsrc\0\0\0" + struct.pack("<IIII", len(section), rva, len(section), raw) + b"\0" * 16
    head = dos + coff + bytes(optional) + table
    return head + b"\0" * (raw - len(head)) + section


SITE_SCRIPT = r"""#!/usr/bin/env bash
# Plays the chain of the website: records the command, its arguments and the folder it runs in,
# asks a word on the terminal before it publishes, then copies the files of releases/files, as they
# lie there, into the hosting, which keeps no other file.
set -eu
printf '%s %s\n' "$*" "$PWD" >> calls.log
if [ -f "fail-$1" ]; then exit 3; fi
if [ "$1" = publish ]; then
  IFS= read -r word || word=""
  printf 'asked %s\n' "$word" >> calls.log
  echo "website: publishing"
  rm -rf hosting/files
  cp -r releases/files hosting/files
fi
"""

BOOT = """
import sys
sys.path.insert(0, %(tools)r)
import publish_training as p
p.PUBLIC_KEY = %(public)r
p.published_address = lambda: %(address)r
sys.argv = ["publish_training.py"] + %(args)r
sys.exit(p.main())
"""

NOTES = {"en": "Notes of the test", "fr": "Notes de l'essai", "de": "Notizen", "it": "Note", "es": "Notas"}


class hosting(http.server.SimpleHTTPRequestHandler):
    """The files of a folder, the requests recorded; an address under /moved answers a redirection."""
    seen = []

    def answer(self, body):
        hosting.seen.append((self.command, self.path, self.headers.get("User-Agent", "")))
        if self.path.startswith("/moved/"):
            self.send_response(301)
            self.send_header("Location", self.path[len("/moved"):])
            self.send_header("Content-Length", "0")
            self.end_headers()
        elif body:
            http.server.SimpleHTTPRequestHandler.do_GET(self)
        else:
            http.server.SimpleHTTPRequestHandler.do_HEAD(self)

    def do_GET(self):
        self.answer(True)

    def do_HEAD(self):
        self.answer(False)

    def log_message(self, *args):
        pass


def read(path):
    with open(path, "rb") as f:
        return f.read()


def write(path, data):
    with open(path, "wb") as f:
        f.write(data)


def test_notes():
    """The notes the reader of the feed of the component and the website take."""
    make_feed.check_notes(NOTES)
    make_feed.check_notes(dict(NOTES, en="Version 1.2.3 @ home, a@b without a domain\tand a tab"))
    for refused, said in (({"fr": "Notes"}, "need a text in en, de, it, es"),
                          (dict(NOTES, zh="说明"), "in no language of the component"),
                          (dict(NOTES, it=3), "not a text"),
                          (dict(NOTES, es="  "), "not a text"),
                          (dict(NOTES, de="a\nb"), "line end"),
                          (dict(NOTES, de="a\x85b"), "control character"),
                          (dict(NOTES, en="x" * 4097), "longer than 4096 bytes"),
                          (dict(NOTES, fr="é" * 2049), "longer than 4096 bytes"),
                          (dict(NOTES, en="Write to someone@example.org"), "e-mail address"),
                          ([], "not texts by language")):
        try:
            make_feed.check_notes(refused)
            check(False, "notes refused: %s" % said)
        except ValueError as e:
            check(said in str(e), "notes refused for the right reason (%s): %s" % (said, e))
    # The notes of the first version are in the sources, in the five languages.
    version = make_feed.source_version()
    check(os.path.isfile(make_feed.notes_path(version)), "the sources hold the notes of version %s" % version)
    make_feed.read_notes(None, version)


def test_feed(work, version):
    """The feed that the reader of the component takes (core/feed.cpp)."""
    installer = os.path.join(work, "feed-installer.exe")
    write(installer, program_with_version(version))
    now = 1796083200
    feed = make_feed.make_feed(version, installer, dict(NOTES, fr="Notes de l'\u00e9t\u00e9"), now=now)
    min_albireo, integration = make_feed.requirements()
    check(min_albireo == make_feed.define("ALBIREO_TRAINING_MIN_ALBIREO") and integration >= 1,
          "the requirements of the component are those of common/version.h")
    stable = feed["channels"]["stable"]
    check(sorted(feed) == ["channels", "expires", "product"] and feed["product"] == "albireo-training" and
          sorted(feed["channels"]) == ["stable"], "the feed holds the members its reader takes: %s" % sorted(feed))
    check(sorted(stable) == ["date", "installer", "integration", "min_albireo", "notes", "version"],
          "the channel holds the members its reader takes: %s" % sorted(stable))
    check(feed["expires"] == now + 365 * 86400, "the feed holds for 365 days by default")
    check(len(stable["date"]) == 10 and stable["date"][4] == "-" and stable["date"][7] == "-",
          "the feed gives the day of the publication: %s" % stable["date"])
    check(stable["installer"] == {"file": "albireo-training-setup-%s.exe" % version,
                                  "size": os.path.getsize(installer), "sha256": make_feed.sha256_of(installer)},
          "the feed names the installer beside it")
    check(list(stable["notes"]) == list(make_feed.LANGUAGES), "the notes come in the order of the languages")
    data = make_feed.feed_bytes(feed)
    check(b"\r" not in data and data.endswith(b"}\n") and "é".encode("utf-8") in data,
          "the feed has LF ends of line and its texts in UTF-8")
    for days in (0, 3651):
        try:
            make_feed.make_feed(version, installer, NOTES, valid_days=days)
            check(False, "a feed of %d days is refused" % days)
        except ValueError:
            pass
    try:
        make_feed.make_feed(version, installer, dict((language, "x" * 4096) for language in make_feed.LANGUAGES),
                            now=now)
    except ValueError:
        check(False, "notes at their bound fit the feed")
    write(installer, b"MZ not a program")
    try:
        make_feed.make_feed(version, installer, NOTES)
        check(False, "a file without version resource is refused")
    except ValueError as e:
        check("carries no version resource" in str(e), "a file without version resource is refused: %s" % e)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    signer = os.path.abspath(sys.argv[1])
    version = make_feed.source_version()
    work = tempfile.mkdtemp(prefix="albireo-training-publication-")
    site = os.path.join(work, "site")
    # The folder of the publication in the chain, and the folder the hosting serves at the same path.
    dist = os.path.join(site, "releases", "files", "albireo-training", "dist")
    hosted = os.path.join(site, "hosting", "files", "albireo-training", "dist")
    calls = os.path.join(site, "calls.log")
    os.makedirs(os.path.join(site, "tools"))
    os.makedirs(os.path.join(site, "hosting"))
    write(os.path.join(site, "tools", "site.sh"), SITE_SCRIPT.encode("utf-8"))
    key = os.path.join(work, "keys", "feed.key")
    public = os.path.join(work, "sources", "feed-public-key.pem")
    installer = os.path.join(work, "albireo-training-setup.exe")
    write(installer, program_with_version(version))
    notes = os.path.join(work, "notes.json")
    write(notes, json.dumps(NOTES).encode("utf-8"))

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(
        hosting, directory=os.path.join(site, "hosting")))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = "http://127.0.0.1:%d/files/albireo-training/dist" % server.server_address[1]
    # The requests to this computer go straight to it, whatever proxy the system names.
    env = dict(os.environ, no_proxy="127.0.0.1", NO_PROXY="127.0.0.1")

    def run(args, terminal="", base=address):
        code = BOOT % {"tools": TOOLS, "public": public, "address": base, "args": args}
        r = subprocess.run([sys.executable, "-c", code], input=terminal, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, universal_newlines=True, env=env)
        return r.returncode, r.stdout

    def called():
        if not os.path.isfile(calls):
            return []
        with open(calls, encoding="utf-8") as f:
            return f.read().splitlines()

    common = [installer, "--any-folder", "--key", key, "--sign", signer, "--notes", notes, "--wait", "1",
              "--site", site, "--version", version]
    check_alone = ["--check", "--site", site, "--wait", "1"]
    try:
        test_notes()
        test_feed(work, version)
        # The program made here is read as the installer of its version.
        check(make_feed.installer_version(installer) == version, "the version resource of the test installer is read")

        # The pair of keys of the feed: made once, the public key in the sources, checked; never made again.
        code, out = run(["--check-key", "--key", key, "--sign", signer])
        check(code == 1 and "no public key of the feed" in out, "without the public key, the check of the key says so")
        code, out = run([installer, "--any-folder", "--key", key, "--sign", signer, "--notes", notes, "--site", site,
                         "--version", version, "--dry-run"])
        check(code == 1 and "make the pair once with --create-key" in out,
              "without the public key in the sources, no installer is published: %s" % out)
        # A private key in a repository of git is refused, nothing written (0.2.0).
        tracked = os.path.join(work, "repository")
        os.makedirs(os.path.join(tracked, ".git"))
        code, out = run(["--create-key", "--key", os.path.join(tracked, "keys", "feed.key"), "--sign", signer])
        check(code == 1 and "repository of git" in out and not os.path.exists(os.path.join(tracked, "keys")) and
              not os.path.exists(public), "a private key in a repository of git is refused: %s" % out)
        code, out = run(["--create-key", "--key", key, "--sign", signer])
        check(code == 0 and os.path.isfile(key) and os.path.isfile(public), "the pair of keys is made: %s" % out)
        check(b"PUBLIC KEY" in read(public) and b"PRIVATE" not in read(public) and b"\r" not in read(public),
              "the sources receive the public key alone, with LF ends of line")
        check(os.stat(key).st_mode & 0o077 == 0, "the private key is readable by its owner alone")
        saved_public = read(public)
        code, out = run(["--create-key", "--key", key, "--sign", signer])
        check(code == 1 and "exists" in out and read(public) == saved_public, "an existing key is never replaced")
        code, out = run(["--check-key", "--key", key, "--sign", signer])
        check(code == 0 and "signs what the public key of the sources verifies" in out, "the key is checked: %s" % out)
        # A private key of the feed that other accounts read signs nothing (0.12.0).
        os.chmod(key, 0o644)
        code, out = run(["--check-key", "--key", key, "--sign", signer])
        os.chmod(key, 0o600)
        check(code == 1 and "other accounts" in out, "a private key that other accounts read is refused: %s" % out)
        other_key = os.path.join(work, "keys", "other.key")
        subprocess.run([signer, "keygen", other_key, os.path.join(work, "other.pem")], check=True,
                       stdout=subprocess.DEVNULL)
        code, out = run(["--check-key", "--key", other_key, "--sign", signer])
        check(code == 1 and "is not the key of the public key of the sources" in out, "another key is refused")

        # The installer is published only when the build embedded the public key of the sources, which the record
        # beside it tells.
        record = os.path.join(work, publish_training.KEY_RECORD)
        for content, said in ((None, "no albireo-training-feed-key.sha256 beside the installer"),
                              (b"none\n", "built without the public key of the feed"),
                              (b"0" * 64 + b"\n", "built with another public key of the feed")):
            if content is None:
                if os.path.exists(record):
                    os.remove(record)
            else:
                write(record, content)
            code, out = run(common + ["--dry-run"])
            check(code == 1 and said in out, "an installer without the key of the sources is refused: %s" % out)
        write(record, (publish_training.embedded_key_digest(public) + "\n").encode("ascii"))
        # The digest of the key as the build embeds it: the same with LF or CRLF ends of line, and the same with
        # a mark of byte order at its head, which an editor of Windows writes and which the build leaves out.
        crlf = os.path.join(work, "crlf.pem")
        write(crlf, read(public).replace(b"\n", b"\r\n"))
        check(publish_training.embedded_key_digest(crlf) == publish_training.embedded_key_digest(public),
              "the digest of the key does not depend on the ends of its lines")
        marked = os.path.join(work, "marked.pem")
        write(marked, b"\xef\xbb\xbf" + read(public))
        check(publish_training.embedded_key_digest(marked) == publish_training.embedded_key_digest(public),
              "the digest of the key does not depend on a mark of byte order at its head")

        # The version meant must be that of the sources, and notes named for another version are refused.
        code, out = run(common[:-2])
        check(code == 1 and "--version names the version" in out, "a publication names its version: %s" % out)
        code, out = run(common[:-1] + ["0.0.1"])
        check(code == 1 and "not 0.0.1" in out, "another version than that of the sources is refused: %s" % out)
        other_notes = os.path.join(work, "albireo-training-notes-0.0.2.json")
        write(other_notes, read(notes))
        code, out = run([other_notes if x == notes else x for x in common])
        check(code == 1 and "those of version 0.0.2" in out, "the notes of another version are refused: %s" % out)
        check(not os.path.exists(dist), "a refused version writes nothing")

        # The chain of the website must be there, of the version that takes the files of the component.
        code, out = run([os.path.join(work, "nowhere") if x == site else x for x in common])
        check(code == 1 and "no chain of the website" in out, "a folder without the chain stops the publication")
        code, out = run(common)
        check(code == 1 and "version unknown (no file VERSION)" in out and "tools/site.sh update" in out,
              "a chain without version stops the publication: %s" % out)
        write(os.path.join(site, "VERSION"), b"1.0.8\n")
        code, out = run(common)
        check(code == 1 and "is version 1.0.8" in out and "from version 1.0.9 on" in out,
              "an earlier chain stops the publication: %s" % out)
        check(publish_training.site_version(site) == (1, 0, 8), "the version of the chain is read")
        write(os.path.join(site, "VERSION"), b"1.0.10\n")
        code, out = run(common)
        check(code == 1 and "no folder releases/files" in out and "tools/site.sh setup" in out,
              "a chain without its folder of files stops the publication: %s" % out)
        check(not os.path.exists(os.path.join(site, "releases")) and called() == [],
              "a publication stopped there writes nothing")
        os.makedirs(os.path.join(site, "releases", "files", "albireo", "dist"))
        write(os.path.join(site, "releases", "files", "albireo", "dist", "albireo-setup-online-9.9.9.exe"), b"another")
        real_site = os.path.realpath(site)
        check(publish_training.check_site(site) == (real_site, os.path.join(real_site, "releases", "files",
                                                                            "albireo-training", "dist")),
              "the folder of the publication has the layout of the website in the chain")

        # A dry run writes nothing and publishes nothing; it says that the first version turns the page.
        code, out = run(common + ["--dry-run"])
        check(code == 0 and "dry run: nothing written, nothing published" in out, "the dry run ends well: %s" % out)
        check("first version on the website" in out and "Albireo %s at least" % make_feed.requirements()[0] in out,
              "the dry run tells the first version and the version of Albireo it needs: %s" % out)
        check(not os.path.exists(dist) and called() == [], "the dry run writes nothing and runs no chain")

        # Notes that the copies or the website would refuse stop the publication.
        for name, refused, said in (("addressed.json", dict(NOTES, fr="Contact : quelqu.un@example.org"),
                                     'the notes of "fr" hold an e-mail address'),
                                    ("partial.json", {"en": "Notes"}, "the notes need a text in fr, de, it, es")):
            path = os.path.join(work, name)
            write(path, json.dumps(refused).encode("utf-8"))
            code, out = run([path if x == notes else x for x in common])
            check(code == 1 and said in out, "refused notes stop the publication: %s" % out)
        check(not os.path.exists(dist) and called() == [], "refused notes write nothing")

        # An installer of another version is refused.
        other = os.path.join(work, "other.exe")
        write(other, program_with_version("0.0.1"))
        code, out = run([other] + common[1:])
        check(code == 1 and "installs version 0.0.1" in out, "the installer of another version is refused: %s" % out)
        check(not os.path.exists(dist), "a refused installer writes nothing")

        # A writing that fails leaves the folder as it was, and the files being written bear hidden names,
        # which the chain does not publish.  The signing program played here lists the folder, then fails.
        os.makedirs(dist)
        write(os.path.join(dist, "albireo-training-setup-0.0.9.exe"), b"an earlier installer")
        name = "albireo-training-setup-%s.exe" % version
        listing = os.path.join(work, "listing")
        failing = os.path.join(work, "failing-sign")
        write(failing, ('#!/bin/sh\nls -A "$(dirname "$3")" > "%s"\nexit 1\n' % listing).encode("utf-8"))
        os.chmod(failing, 0o755)
        try:
            publish_training.write_release(installer, dist, name, make_feed.sha256_of(installer), {"channels": {}},
                                           failing, key)
            check(False, "a signature that fails stops the writing")
        except subprocess.CalledProcessError:
            pass
        check(os.listdir(dist) == ["albireo-training-setup-0.0.9.exe"], "a writing that fails leaves the folder as "
              "it was: %s" % os.listdir(dist))
        written = sorted(read(listing).decode("utf-8").split())
        check(written == [".albireo-training-setup-%s.exe.partial" % version, ".feed.json.new",
                          "albireo-training-setup-0.0.9.exe"],
              "the files being written bear hidden names: %s" % written)

        # The files written alone: the chain is left to the publisher, who is told how the publication ends.
        code, out = run(common + ["--deposit"])
        check(code == 0 and called() == [], "the files are written without the chain: %s" % out)
        check(sorted(os.listdir(dist)) == ["albireo-training-setup-%s.exe" % version, "feed.json", "feed.json.sig"],
              "the folder holds the three files, the earlier installer gone: %s" % sorted(os.listdir(dist)))
        check("(cd %s && tools/site.sh publish --prune) && " % real_site in out and
              "--check --site %s" % real_site in out,
              "the commands that end the publication are given: %s" % out)
        code, out = run(check_alone[:-1] + ["0"])
        check(code == 1 and "does not serve the feed" in out, "files that the chain has not published are not online")

        # The publication: the files written, the chain run in its folder, the hosting checked.
        write(os.path.join(dist, "albireo-training-setup-0.0.8.exe"), b"another earlier installer")
        hosting.seen = []
        before = time.time()
        code, out = run(common, terminal="word-of-the-terminal\n")
        check(code == 0 and "the website serves version %s" % version in out, "the publication ends well: %s" % out)
        check("first version on the website" not in out, "a feed in place is no first version")
        check(called() == ["status " + real_site, "publish --prune " + real_site, "asked word-of-the-terminal"],
              "the chain runs status, then publish, in its folder, the terminal its own: %s" % called())
        check("website: publishing" in out, "the chain writes on the terminal of the publisher")
        check("word-of-the-terminal" not in out, "the program shows nothing of what the chain is told")
        check(sorted(os.listdir(dist)) == [name, "feed.json", "feed.json.sig"], "the folder holds the three files, "
              "the earlier installer gone: %s" % sorted(os.listdir(dist)))
        check(os.listdir(os.path.join(site, "releases", "files", "albireo", "dist")) ==
              ["albireo-setup-online-9.9.9.exe"], "the files of another product stay as they are")
        feed = read(os.path.join(dist, "feed.json"))
        published = json.loads(feed.decode("utf-8"))
        stable = published["channels"]["stable"]
        check(b"\r" not in feed and feed.endswith(b"}\n"), "the feed has LF ends of line")
        check(stable["version"] == version and stable["notes"]["fr"] == "Notes de l'essai" and
              stable["installer"] == {"file": name, "size": os.path.getsize(installer),
                                      "sha256": make_feed.sha256_of(installer)}, "the feed describes the installer")
        check(before + 365 * 86400 - 5 <= published["expires"] <= time.time() + 365 * 86400 + 5,
              "the feed holds for a year from its publication")
        check(read(os.path.join(dist, name)) == read(installer), "the installer is copied as it is")
        check(subprocess.run([signer, "verify", os.path.join(dist, "feed.json"), public],
                             stdout=subprocess.DEVNULL).returncode == 0, "the signature of the feed verifies")
        check(subprocess.run([signer, "verify", os.path.join(dist, "feed.json"), os.path.join(work, "other.pem")],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode != 0,
              "another key does not verify the feed")
        check(all(read(os.path.join(hosted, f)) == read(os.path.join(dist, f)) for f in os.listdir(dist)),
              "the hosting holds the files of the folder")
        check(hosting.seen and all(agent == "Albireo-Training/%s" % version for _, _, agent in hosting.seen),
              "the requests carry the name of the programs: %s" % hosting.seen)
        check(("HEAD", "/files/albireo-training/dist/" + name, "Albireo-Training/%s" % version) in hosting.seen,
              "the size the hosting announces is asked before the installer")

        # The same version published again for less time than the feed in place is refused, the installed copies
        # refusing such a feed as a replay; for longer, it renews the feed, with a new signature.
        saved_feed = read(os.path.join(dist, "feed.json"))
        saved_sig = read(os.path.join(dist, "feed.json.sig"))
        code, out = run(common + ["--deposit", "--valid-days", "30"])
        check(code == 1 and "the installed copies would refuse it" in out and
              read(os.path.join(dist, "feed.json")) == saved_feed and
              read(os.path.join(dist, "feed.json.sig")) == saved_sig,
              "the same version for less time leaves the feed in place: %s" % out)
        renewing = common + ["--valid-days", "400"]
        before = time.time()
        code, out = run(renewing + ["--deposit"])
        renewed = json.loads(read(os.path.join(dist, "feed.json")).decode("utf-8"))
        check(code == 0 and before + 400 * 86400 - 5 <= renewed["expires"] <= time.time() + 400 * 86400 + 5 and
              read(os.path.join(dist, "feed.json.sig")) != saved_sig, "the same version renews its feed: %s" % out)
        code, out = run(renewing, terminal="\n")
        check(code == 0, "the renewed feed is published: %s" % out)

        # The check alone, then against a hosting that serves something else.
        code, out = run(check_alone)
        check(code == 0 and "the website serves version" in out, "the check alone ends well: %s" % out)
        saved = read(os.path.join(hosted, "feed.json"))
        write(os.path.join(hosted, "feed.json"), saved + b" ")
        code, out = run(check_alone)
        check(code == 1 and "does not serve the feed" in out, "another feed on the hosting is an error: %s" % out)
        write(os.path.join(hosted, "feed.json"), saved)
        saved = read(os.path.join(hosted, name))
        write(os.path.join(hosted, name), saved[:-1])
        code, out = run(check_alone)
        check(code == 1 and "announces an installer" in out, "another size on the hosting is an error: %s" % out)
        write(os.path.join(hosted, name), saved[:-1] + bytes([saved[-1] ^ 1]))
        code, out = run(check_alone)
        check(code == 1 and "serves another installer" in out, "another installer of the same size is an error")
        write(os.path.join(hosted, name), saved)
        os.remove(os.path.join(hosted, name))
        code, out = run(check_alone)
        check(code == 1 and "does not serve %s" % name in out, "a missing installer is an error: %s" % out)
        write(os.path.join(hosted, name), saved)
        code, out = run(check_alone, base=address.replace("/files/", "/moved/files/"))
        check(code == 1 and "redirects" in out, "a redirection is an error: %s" % out)

        # A chain that fails stops the publication, which says how it ends.
        os.remove(calls)
        write(os.path.join(site, "fail-publish"), b"")
        code, out = run(renewing)
        check(code == 1 and "tools/site.sh publish --prune ended with code 3" in out and
              "the publication ends, once the cause is removed, with:" in out and "--check" in out,
              "a failure of the chain stops the publication: %s" % out)
        os.remove(os.path.join(site, "fail-publish"))
        os.remove(calls)
        write(os.path.join(site, "fail-status"), b"")
        code, out = run(renewing)
        check(code == 1 and called() == ["status " + real_site], "a failure of status runs no publish: %s" % called())
        os.remove(os.path.join(site, "fail-status"))

        # A feed that announces a later version is not replaced.
        saved = read(os.path.join(dist, "feed.json"))
        later = json.loads(saved.decode("utf-8"))
        later["channels"]["stable"]["version"] = "99.0.0"
        write(os.path.join(dist, "feed.json"), json.dumps(later).encode("utf-8"))
        code, out = run(common)
        check(code == 1 and "already announces 99.0.0" in out, "a later version announced stops the publication")
        write(os.path.join(dist, "feed.json"), saved)

        # A folder of the chain made anew holds no feed: the feed the website serves is the baseline then, and a
        # website out of reach leaves the folder alone, which the program says.
        saved_hosted = read(os.path.join(hosted, "feed.json"))
        later = json.loads(saved_hosted.decode("utf-8"))
        later["channels"]["stable"]["version"] = "99.0.0"
        write(os.path.join(hosted, "feed.json"), json.dumps(later).encode("utf-8"))
        os.remove(os.path.join(dist, "feed.json"))
        code, out = run(renewing + ["--dry-run"])
        check(code == 1 and "the website already announces 99.0.0" in out,
              "a later version the website serves stops the publication: %s" % out)
        code, out = run(renewing + ["--dry-run"], base="http://127.0.0.1:9/files/albireo-training/dist")
        check(code == 0 and "the feed the website serves cannot be read" in out and "dry run" in out,
              "a website out of reach leaves the feed of the folder as the baseline: %s" % out)
        code, out = run(renewing + ["--deposit"], base="http://127.0.0.1:9/files/albireo-training/dist")
        check(code == 1 and "holds no feed" in out and not os.path.exists(os.path.join(dist, "feed.json")),
              "a folder without feed and a website out of reach stop the publication: %s" % out)
        write(os.path.join(dist, "feed.json"), saved)
        write(os.path.join(hosted, "feed.json"), saved_hosted)

        # The address checked is that of the copies of the component, in the layout the website gives to the
        # files of each product, files/<product>/dist.
        check(publish_training.published_address() == "https://cydral-technology.eu/files/albireo-training/dist",
              "the publication is checked under files/albireo-training/dist: %s" % publish_training.published_address())

        # The program has no part in the transfer: nothing in it names a session or a password file.
        for tool in ("publish_training.py", "make_feed.py"):
            with open(os.path.join(TOOLS, tool), encoding="utf-8") as f:
                source = f.read().lower()
            for word in ("ftplib", "paramiko", "getpass", "sftp", "lftp", "password", "cydral_ftp", "cydral-ftp"):
                check(word not in source, "%s does not name %s" % (tool, word))
    finally:
        server.shutdown()
        shutil.rmtree(work, ignore_errors=True)
    if FAILED:
        print("test_publish_training: %d test(s) failed" % len(FAILED))
        return 1
    print("test_publish_training: all tests passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
