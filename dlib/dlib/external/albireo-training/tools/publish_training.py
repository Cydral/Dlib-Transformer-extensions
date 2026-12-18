# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
r"""
Publishes a version of Albireo-Training on the website: puts its installer in the folder of the chain
of the website that holds the files of Albireo-Training, beside the update feed that announces it,
written and signed, has the chain publish the three files, then checks what the website serves.

    python3 publish_training.py [<albireo-training-setup.exe>] --version <x.y.z> --key <private key>
                                [--notes <notes.json>] [--sign <albireo-sign>] [--site <folder>]
                                [--valid-days <days>] [--deposit] [--dry-run] [--wait <seconds>]
    python3 publish_training.py --check [--site <folder>] [--wait <seconds>]
    python3 publish_training.py --check-key --key <private key> [--sign <albireo-sign>]
    python3 publish_training.py --create-key --key <private key> [--sign <albireo-sign>]

The installer is by default the one that the build of the component makes in the copy of the
repository of the production chain on Windows, %USERPROFILE%\work\Dlib-Transformer-extensions,
read under WSL (/mnt/c/Users/<user>/work/Dlib-Transformer-extensions/build-training/bin); an
installer named elsewhere is refused unless --any-folder is given.

The chain of the website lies in <site> (~/work/cydral-website by default).  It publishes the files
of its folder releases/files under files/ of the website, in one folder files/<product>/dist/ per
product: the folder of the publication is <site>/releases/files/albireo-training/dist, served as
files/albireo-training/dist/.  The repository holds the sources alone, and nothing of a publication
is written in it.  The chain must be of version 1.0.9 at least (its file VERSION), the first that
takes the files of Albireo-Training; the program stops before it writes anything otherwise.  The
first feed in that folder turns the announcement of the website into the page of the product.

The version is that of common/version.h, which must also be the version the installer carries in
its resources and the one --version names: a publication of other sources than those of the
version meant is refused before anything is written.  The release notes are those of
notes/<version>.json, or of --notes when its name holds the same version, in the five languages of
the component.  The installer is copied into the folder of the publication as
albireo-training-setup-<version>.exe, and the installers of the other versions leave it.  The feed
(tools/make_feed.py) names the installer beside it, with its size and its SHA-256, the first
version of Albireo the component needs, the day of the publication and the time until which the
installed copies take it (--valid-days, 365 by default: publishing the same version again renews
it, and a feed taken for less time than the one in place is refused, since the installed copies
would refuse it as the replay of a former feed; a version is withdrawn by publishing a later one,
never an earlier one).  The feed in place is that of the folder of the publication and the one the
website serves, which the program reads first; a website that cannot be read leaves the feed of the
folder alone, which the program says, and stops a publication whose folder holds no feed, a dry run
excepted.  The program writes the feed with LF ends of line, signs it
with albireo-sign, checks the signature with the public key of the sources, which the programs
embed, and puts the installer, then the signature and the feed in place of the former ones.  A
failure before that leaves the folder as it is, and the files being written bear names that start
with a dot, which the chain does not publish.

The website alone carries the files to its hosting.  The program runs tools/site.sh status and
tools/site.sh publish --prune from <site>, on the terminal of the publisher, where the chain may ask
for what it needs, and stops when one of the two ends with an error: the publication removes from
the hosting, in the same session, the installers that no feed names any more, those of the former
versions of every product, and nothing else.  The program opens no session with the hosting, and it
neither reads, keeps nor passes on anything of its access.  --deposit stops once the three files are
written: the chain of the website publishes them when the publisher runs it (tools/site.sh publish
--prune from <site>), with the files of another product for instance, and --check then ends the
publication.

The installer is published only when it embeds the public key of the sources: the build writes the SHA-256 of
the key it embedded beside the programs (albireo-training-feed-key.sha256, "none" without key), its lines ended by
LF, which the program compares with resources/feed-public-key.pem read the same way; an installer named elsewhere
keeps that file beside it.

The publication ends once the website serves the feed and its signature as they were written, and
the installer by its size and its SHA-256, at the address the installed copies read,
ALBIREO_TRAINING_DISTRIBUTION_URL of common/version.h (within --wait seconds, 300 by default).
--check makes that last check alone, for the folder as it is.

--check-key checks, before the installer is even built, that the private key signs what the public
key of the sources verifies: a feed signed with another key would be ignored by every installed
copy.  --create-key makes the pair once, on the system of the publisher: the private key at --key,
which must not exist yet, readable by its owner alone, and the public key of the sources
(resources/feed-public-key.pem), which it replaces and which is committed before the installer is
built.  The pair is the component's own, apart from the keys of Albireo.  The copies installed
before trust the former key alone: they ignore the feeds of the new one until they are installed
again.

--dry-run checks the installer, the version, the notes and the folder of the website, and prints
what would be done: it writes nothing and publishes nothing.  albireo-sign is searched in
build-training/bin and build-albireo/bin of the repository, then in the PATH.
"""
import argparse
import glob
import hashlib
import http.client
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import make_feed  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
# The folder of the chain of the website on the system of the publisher and, in it, the folder of
# the publication: the chain serves releases/files/<path> as files/<path> of the website.
SITE = os.path.join("~", "work", "cydral-website")
PUBLICATION = ("releases", "files", "albireo-training", "dist")
# The first version of the chain of the website that takes the files of Albireo-Training.
SITE_VERSION = (1, 0, 9)
# The public key of the feed, which the programs embed when it is there at their configuration.
PUBLIC_KEY = os.path.join(HERE, "..", "resources", "feed-public-key.pem")

# The copy of the repository of the production chain on Windows, under its profile folder.
CHAIN_FOLDER = ("work", "Dlib-Transformer-extensions")
CHAIN_INSTALLER = ("build-training", "bin", "albireo-training-setup.exe")
# The SHA-256 of the public key the programs embed, which the build writes beside them ("none" without key).
KEY_RECORD = "albireo-training-feed-key.sha256"


def embedded_key_digest(path):
    """The SHA-256 of the public key of path as the build embeds it: its lines without their ends, each ended by
    LF, so that a checkout that writes CRLF, or an editor of Windows that writes a mark of order at the head of
    the file, gives the same digest as the build, which reads the lines of the file."""
    with open(path, "rb") as f:
        text = f.read().decode("utf-8-sig", "replace")
    lines = [line.rstrip("\r") for line in text.split("\n")]
    return hashlib.sha256("".join(line + "\n" for line in lines if line).encode("ascii", "replace")).hexdigest()


def windows_profile():
    """The profile folder of the Windows user, as WSL reads it: /mnt/c/Users/<user>."""
    try:
        out = subprocess.run(["cmd.exe", "/c", "echo %USERPROFILE%"], capture_output=True, text=True,
                             cwd="/mnt/c", timeout=30).stdout.strip()
        if out and "%" not in out:
            path = subprocess.run(["wslpath", "-u", out], capture_output=True, text=True, timeout=30).stdout.strip()
            # A folder that the checks of the production chain can rest on: absolute, and there.
            if os.path.isabs(path) and os.path.isdir(path):
                return path
    except (OSError, subprocess.SubprocessError):
        pass
    raise RuntimeError("the profile folder of Windows cannot be read from here (cmd.exe and wslpath of WSL): "
                       "name the installer, with --any-folder")


def chain_installer():
    return os.path.join(windows_profile(), *(CHAIN_FOLDER + CHAIN_INSTALLER))


def verify_command(signer, path):
    """The command that checks the signature of path with the public key of the sources: albireo-sign
    without a key would check it with the key of Albireo."""
    return [signer, "verify", path, PUBLIC_KEY]


def installer_name(version):
    return "albireo-training-setup-%s.exe" % version


def find_signer(given):
    if given:
        return given
    for tree in ("build-training", "build-albireo"):
        bin_dir = os.path.join(ROOT, tree, "bin")
        for name in ("albireo-sign", "albireo-sign.exe"):
            for folder in (bin_dir, os.path.join(bin_dir, "Release")):
                path = os.path.join(folder, name)
                if os.path.isfile(path):
                    return path
    found = shutil.which("albireo-sign")
    if not found:
        raise RuntimeError("albireo-sign not found: build the component, or give its path with --sign")
    return found


def compare(a, b):
    x = [int(p) for p in a.split(".")]
    y = [int(p) for p in b.split(".")]
    return (x > y) - (x < y)


def remove_quietly(path):
    try:
        os.remove(path)
    except OSError:
        pass


def published_feed(feed_path):
    """The version the feed at feed_path announces and the time until which the copies take it, or (None, None)
    when there is no readable feed."""
    try:
        with open(feed_path, encoding="utf-8") as f:
            feed = json.load(f)
        return feed["channels"]["stable"]["version"], int(feed.get("expires", 0))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None, None


def published_version(feed_path):
    """The version the feed at feed_path announces, or None when there is no readable feed."""
    return published_feed(feed_path)[0]


def check_installer_key(installer):
    """Raises RuntimeError unless the installer was built with the public key of the sources, as the record the
    build writes beside it says: the copies it installs would otherwise ignore every feed."""
    if not os.path.isfile(PUBLIC_KEY):
        raise RuntimeError("the sources hold no public key of the feed (resources/feed-public-key.pem): make the pair "
                           "once with --create-key, commit the public key, then build the installer")
    record = os.path.join(os.path.dirname(os.path.abspath(installer)), KEY_RECORD)
    try:
        with open(record, encoding="ascii") as f:
            built = f.readline().strip()
    except (OSError, UnicodeDecodeError):
        raise RuntimeError("no %s beside the installer: build the component again, and keep that file beside its "
                           "installer" % KEY_RECORD)
    if built == "none":
        raise RuntimeError("the installer was built without the public key of the feed: commit "
                           "resources/feed-public-key.pem, then build it again")
    if built != embedded_key_digest(PUBLIC_KEY):
        raise RuntimeError("the installer was built with another public key of the feed than that of the sources: "
                           "build it again")


def check_against(published, until, version, expires, where):
    """Raises RuntimeError when the feed of where announces a later version than version, or the same version taken
    longer than expires: the installed copies refuse such a feed as the replay of a former one, the one they read
    last staying theirs.  A version is withdrawn by publishing a later one."""
    if published is None:
        return
    if compare(version, published) < 0:
        raise RuntimeError("%s already announces %s, later than %s: a version is withdrawn by publishing a later one" %
                           (where, published, version))
    if compare(version, published) == 0 and expires < until:
        raise RuntimeError("%s announces %s until %s already, later than the %s this publication gives: the "
                           "installed copies would refuse it; give --valid-days enough days, or publish a later "
                           "version" % (where, version, time.strftime("%Y-%m-%d", time.gmtime(until)),
                                        time.strftime("%Y-%m-%d", time.gmtime(expires))))


def check_newer(feed_path, version, expires):
    """check_against() for the feed of the folder of the publication."""
    published, until = published_feed(feed_path)
    check_against(published, until, version, expires, "the feed")


def served_feed(agent):
    """The version of the feed the website serves and the time until which the copies take it, (None, None) when
    the website serves no feed (HTTP 404); raises RuntimeError when it cannot be read otherwise."""
    try:
        data = fetch(published_address() + "/feed.json", make_feed.FEED_BYTES, agent)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return None, None
        raise RuntimeError("the feed the website serves cannot be read (HTTP %d)" % e.code)
    except (OSError, http.client.HTTPException) as e:
        raise RuntimeError("the feed the website serves cannot be read (%s)" % e)
    try:
        feed = json.loads(data.decode("utf-8"))
        return feed["channels"]["stable"]["version"], int(feed.get("expires", 0))
    except (ValueError, KeyError, TypeError, AttributeError, UnicodeDecodeError):
        raise RuntimeError("the website serves a feed that cannot be read")


def write_release(installer, dist, name, sha, feed, signer, key):
    """Puts the installer and the signed feed in dist, the installers of the other versions leaving
    it; returns the names of those that left.  The files being written bear hidden names, which the
    chain of the website does not publish: an interruption leaves nothing that it would take."""
    feed_path = os.path.join(dist, "feed.json")
    target = os.path.join(dist, name)
    partial = os.path.join(dist, "." + name + ".partial")
    new = os.path.join(dist, ".feed.json.new")
    # The files being written are created anew: an entry left under their names, a link included, goes first.
    for path in (partial, new, new + ".sig"):
        remove_quietly(path)
    try:
        with open(installer, "rb") as source, open(partial, "xb") as copy:
            shutil.copyfileobj(source, copy, 1 << 20)
        if make_feed.sha256_of(partial) != sha:
            raise RuntimeError("the copy of the installer differs from it: %s" % partial)
        make_feed.write_feed(new, feed, exclusive=True)
        subprocess.run([signer, "sign", key, new], check=True)
        subprocess.run(verify_command(signer, new), check=True)
        os.replace(partial, target)
        os.replace(new + ".sig", feed_path + ".sig")
        os.replace(new, feed_path)
    finally:
        remove_quietly(partial)
        remove_quietly(new)
        remove_quietly(new + ".sig")
    left = []
    for other in sorted(glob.glob(os.path.join(dist, "albireo-training-setup-*.exe"))):
        if os.path.basename(other) != name:
            os.remove(other)
            left.append(os.path.basename(other))
    return left


# The file systems of Linux that keep the mode and the owner of a file on the computer itself.
LOCAL_FILE_SYSTEMS = ("ext2", "ext3", "ext4", "xfs", "btrfs", "zfs", "f2fs", "jfs", "reiserfs", "nilfs2", "bcachefs",
                      "tmpfs", "overlay", "ecryptfs", "lxfs", "wslfs")


def on_windows_drive(path):
    """
    Whether path, or the folder that would hold it, lies where the rights of a file do not keep it private
    (0.12.0): a drive of Windows that WSL mounts (the folder of a drive letter under /mnt), or any file system that
    is not one of LOCAL_FILE_SYSTEMS, as /proc/self/mountinfo gives it (9p, drvfs, virtiofs, the shares of SMB, NFS
    or of a virtual machine). Under Linux a mountinfo that cannot be read counts as such a place; elsewhere there
    is no drive of WSL.
    """
    real = os.path.realpath(path)
    if re.match(r"^/mnt/[A-Za-z](/|$)", real):
        return True
    if not sys.platform.startswith("linux"):
        return False
    probe = real
    while not os.path.exists(probe) and os.path.dirname(probe) != probe:
        probe = os.path.dirname(probe)
    try:
        best, kind = "", ""
        with open("/proc/self/mountinfo", encoding="utf-8", errors="replace") as f:
            for line in f:
                fields = line.split(" - ")
                if len(fields) != 2:
                    continue
                point = fields[0].split()[4].replace("\\040", " ")
                if (probe == point or probe.startswith(point.rstrip("/") + "/")) and len(point) >= len(best):
                    best, kind = point, fields[1].split()[0]
        return kind not in LOCAL_FILE_SYSTEMS
    except (OSError, IndexError):
        return True


def check_private(key):
    """Raises RuntimeError unless the private key at key is kept where only its account reads it (0.12.0): off the
    drives of Windows that WSL mounts, owned by the account that publishes, and with no right for the group or the
    others. Under Windows the rights of the key are not checked."""
    if os.name == "nt":
        return
    if on_windows_drive(key):
        raise RuntimeError("%s lies on a drive of Windows or a shared file system, whose rights do not keep the key "
                           "of the feed private" % key)
    if os.stat(key).st_mode & 0o077:
        raise RuntimeError("%s can be read by other accounts (chmod 600 it)" % key)
    if os.stat(key).st_uid != os.geteuid():
        raise RuntimeError("%s belongs to another account" % key)


def check_key(signer, key):
    """Raises RuntimeError unless key signs what the public key of the sources verifies."""
    if not os.path.isfile(PUBLIC_KEY):
        raise RuntimeError("the sources hold no public key of the feed (resources/feed-public-key.pem): make the "
                           "pair once with --create-key")
    if not os.path.isfile(key):
        raise RuntimeError("no private key at %s" % key)
    check_private(key)
    folder = tempfile.mkdtemp(prefix="albireo-training-key-")
    try:
        probe = os.path.join(folder, "probe.json")
        with open(probe, "wb") as f:
            f.write(os.urandom(64))
        subprocess.run([signer, "sign", key, probe], check=True, stdout=subprocess.DEVNULL)
        if subprocess.run(verify_command(signer, probe), stdout=subprocess.DEVNULL).returncode != 0:
            raise RuntimeError("%s is not the key of the public key of the sources: the installed copies would "
                               "ignore the feeds it signs" % key)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def inside_repository(path):
    """Whether path lies in a repository of git: a folder .git (or the file .git of a worktree) in its folder or
    above it, links resolved, as relay/tools/make_settings.py reads it."""
    folder = os.path.dirname(os.path.realpath(path))
    while True:
        if os.path.lexists(os.path.join(folder, ".git")):
            return True
        parent = os.path.dirname(folder)
        if parent == folder:
            return False
        folder = parent


def create_key(signer, key):
    """Makes the key pair of the feed: the private key at key, which must not exist and stays outside every
    repository of git, and the public key of the sources, which it replaces."""
    if os.path.lexists(key):
        raise RuntimeError("%s exists: --check-key checks it, and a new pair would make every installed copy "
                           "ignore the feeds it signs" % key)
    if inside_repository(key):
        raise RuntimeError("%s lies in a repository of git: the private key of the feed stays outside every "
                           "repository" % key)
    if os.name != "nt" and on_windows_drive(key):
        raise RuntimeError("%s lies on a drive of Windows or a shared file system, whose rights do not keep the key "
                           "of the feed private" % key)
    folder = os.path.dirname(os.path.abspath(key))
    os.makedirs(folder, mode=0o700, exist_ok=True)
    temp = tempfile.mkdtemp(prefix="albireo-training-key-")
    try:
        public = os.path.join(temp, "feed-public-key.pem")
        subprocess.run([signer, "keygen", key, public], check=True, stdout=subprocess.DEVNULL)
        os.makedirs(os.path.dirname(os.path.abspath(PUBLIC_KEY)), exist_ok=True)
        with open(public, "rb") as f:
            text = f.read()
        # The public key of the sources, with LF ends of line, as the build reads it.
        with open(PUBLIC_KEY, "wb") as f:
            f.write(text.replace(b"\r\n", b"\n"))
    finally:
        shutil.rmtree(temp, ignore_errors=True)


def site_version(site):
    """The version of the chain of the website, the first line of its file VERSION, as a tuple of
    numbers; None when the file is missing or holds no version."""
    try:
        with open(os.path.join(site, "VERSION"), encoding="utf-8") as f:
            text = f.readline().strip()
    except (OSError, UnicodeDecodeError):
        return None
    if not re.match(r"^[0-9]+(\.[0-9]+){1,3}$", text):
        return None
    return tuple(int(n) for n in text.split("."))


def check_site(site):
    """The folder of the chain of the website and, in it, the folder of the publication; raises
    RuntimeError unless site holds the chain, of a version that takes the files of Albireo-Training,
    and the folder where it takes the files it publishes."""
    site = os.path.realpath(os.path.expanduser(site))
    if not os.path.isfile(os.path.join(site, "tools", "site.sh")):
        raise RuntimeError("no chain of the website in %s (tools/site.sh): give its folder with --site" % site)
    found = site_version(site)
    if found is None or found < SITE_VERSION:
        raise RuntimeError("the chain of the website in %s is version %s: it takes the files of Albireo-Training "
                           "from version %s on; update it (tools/site.sh update <package>) before publishing" %
                           (site, ".".join(str(n) for n in found) if found else "unknown (no file VERSION)",
                            ".".join(str(n) for n in SITE_VERSION)))
    if not os.path.isdir(os.path.join(site, *PUBLICATION[:2])):
        raise RuntimeError("the chain of the website has no folder %s in %s: tools/site.sh setup makes it" %
                           ("/".join(PUBLICATION[:2]), site))
    return site, os.path.join(site, *PUBLICATION)


def site_chain(site, *command):
    """Runs tools/site.sh with command from the folder of the website, on the terminal of the
    publisher: nothing of it is read here, and the chain asks what it needs there.  Raises
    RuntimeError when it ends with an error."""
    named = " ".join(command)
    print()
    print("== website: tools/site.sh %s (in %s)" % (named, site))
    code = subprocess.run(["bash", "tools/site.sh"] + list(command), cwd=site).returncode
    if code != 0:
        raise RuntimeError("tools/site.sh %s ended with code %d: nothing more is published" % (named, code))


def published_address():
    """The address of the folder that the installed copies read, that of their feed."""
    address = make_feed.define("ALBIREO_TRAINING_DISTRIBUTION_URL")
    if not re.fullmatch(r"https://[^\s/]+(/[^\s]*)?", address) or address.endswith("/"):
        raise RuntimeError("ALBIREO_TRAINING_DISTRIBUTION_URL of common/version.h is not the address of a folder")
    return address


class no_redirection(urllib.request.HTTPRedirectHandler):
    """The files are read at the address of the programs itself: a redirection is an error."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def open_url(url, agent, method="GET", timeout=60):
    request = urllib.request.Request(url, headers={"User-Agent": agent, "Accept-Encoding": "identity"},
                                     method=method)
    return urllib.request.build_opener(no_redirection).open(request, timeout=timeout)


def fetch(url, limit, agent):
    """The body of url, of limit bytes at most, read as the programs read it."""
    with open_url(url, agent) as r:
        data = r.read(limit + 1)
    if len(data) > limit:
        raise RuntimeError("%s is larger than expected" % os.path.basename(url))
    return data


def check_online(dist, wait):
    """Waits until the website serves the feed and its signature of dist as they are, then checks the
    installer it serves against the feed, its announced size first; raises RuntimeError past wait
    seconds."""
    if not os.path.isfile(os.path.join(dist, "feed.json")) or not os.path.isfile(os.path.join(dist, "feed.json.sig")):
        raise RuntimeError("%s holds no signed feed: no version is published from there yet" % dist)
    with open(os.path.join(dist, "feed.json"), "rb") as f:
        feed = f.read()
    with open(os.path.join(dist, "feed.json.sig"), "rb") as f:
        sig = f.read()
    stable = json.loads(feed.decode("utf-8"))["channels"]["stable"]
    version, installer = stable["version"], stable["installer"]
    base = published_address()
    # The requests carry the name the programs of the version give themselves.
    agent = "Albireo-Training/%s" % version
    deadline = time.time() + wait
    seen = "nothing read yet"
    while True:
        try:
            served = fetch(base + "/feed.json", make_feed.FEED_BYTES, agent)
            if served == feed and fetch(base + "/feed.json.sig", 4096, agent) == sig:
                break
            seen = "another feed or another signature"
        except urllib.error.HTTPError as e:
            if 300 <= e.code < 400:
                raise RuntimeError("the website redirects the address of the feed (HTTP %d): the programs read "
                                   "%s/feed.json itself" % (e.code, base))
            seen = str(e)
        except (OSError, http.client.HTTPException, RuntimeError) as e:
            seen = str(e)
        if time.time() >= deadline:
            raise RuntimeError("the website does not serve the feed of version %s at %s/feed.json after %d seconds "
                               "(%s)" % (version, base, wait, seen))
        time.sleep(10)
    address = base + "/" + installer["file"]
    h = hashlib.sha256()
    size = 0
    try:
        with open_url(address, agent, method="HEAD") as r:
            announced = r.headers.get("Content-Length")
        if announced != str(installer["size"]):
            raise RuntimeError("the website announces an installer of %s bytes, where the feed of version %s names "
                               "%d" % (announced, version, installer["size"]))
        with open_url(address, agent, timeout=120) as r:
            for block in iter(lambda: r.read(1 << 20), b""):
                size += len(block)
                if size > installer["size"]:
                    break
                h.update(block)
    except urllib.error.HTTPError as e:
        raise RuntimeError("the website does not serve %s (HTTP %d)" % (installer["file"], e.code))
    if size != installer["size"] or h.hexdigest() != installer["sha256"]:
        raise RuntimeError("the website serves another installer than the one the feed of version %s names" % version)
    print("the website serves version %s under %s: the feed, its signature and the installer of %d bytes" %
          (version, base, size))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("installer", nargs="?")
    p.add_argument("--key", help="private key of the feed")
    p.add_argument("--notes", help="release notes, notes/<version>.json by default")
    p.add_argument("--sign", help="albireo-sign")
    p.add_argument("--site", default=SITE, help="folder of the chain of the website")
    p.add_argument("--valid-days", type=int, default=make_feed.VALID_DAYS, help="days the installed copies take "
                   "the feed")
    p.add_argument("--deposit", action="store_true", help="write the files of the publication and leave the "
                   "chain of the website to the publisher")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--check", action="store_true")
    p.add_argument("--check-key", action="store_true")
    p.add_argument("--create-key", action="store_true")
    p.add_argument("--wait", type=int, default=300)
    p.add_argument("--version", help="the version meant, which the sources, the installer and the name of the "
                   "notes must carry")
    p.add_argument("--any-folder", action="store_true", help="take an installer of another copy than the one of "
                   "the production chain")
    a = p.parse_args()
    # The steps print in their order, before the messages of albireo-sign and of the website.
    sys.stdout.reconfigure(line_buffering=True)
    if a.check_key or a.check or a.create_key:
        try:
            if a.create_key:
                if not a.key:
                    raise RuntimeError("--key names the private key to make")
                create_key(find_signer(a.sign), a.key)
                print("%s made; the public key of the sources, resources/feed-public-key.pem, is replaced: commit it "
                      "before the installer is built, and keep a copy of the private key apart, without which no "
                      "installed copy receives an update" % a.key)
            if a.check_key:
                if not a.key:
                    raise RuntimeError("--key names the private key that signs the feed")
                check_key(find_signer(a.sign), a.key)
                print("%s signs what the public key of the sources verifies" % a.key)
            if a.check:
                check_online(check_site(a.site)[1], a.wait)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError, subprocess.CalledProcessError,
                http.client.HTTPException) as e:
            print("error: %s" % e, file=sys.stderr)
            return 1
        return 0
    try:
        if not a.installer:
            a.installer = chain_installer()
        elif not a.any_folder:
            chain = os.path.realpath(os.path.join(windows_profile(), *CHAIN_FOLDER))
            if not os.path.realpath(a.installer).startswith(chain + os.sep):
                raise RuntimeError("%s is not in the copy of the production chain, %s: publish the installer of "
                                   "that copy, or give --any-folder" % (a.installer, chain))
        if not os.path.isfile(a.installer):
            raise RuntimeError("no installer at %s: build the component on Windows first" % a.installer)
        version = make_feed.source_version()
        # The version meant, against the sources, then against the name of the notes.
        if not a.version:
            raise RuntimeError("--version names the version to publish, %s for these sources" % version)
        if a.version != version:
            raise RuntimeError("the sources are of version %s, not %s: build and commit version %s first, then publish "
                               "its installer" % (version, a.version, a.version))
        named = re.search(r"\d+\.\d+\.\d+", os.path.basename(a.notes or ""))
        if named and named.group(0) != version:
            raise RuntimeError("the notes %s are those of version %s, not %s" % (a.notes, named.group(0), version))
        check_installer_key(a.installer)
        # The folder of the website, then the key, are checked before anything is written.
        site, dist = check_site(a.site)
        feed_path = os.path.join(dist, "feed.json")
        notes = make_feed.read_notes(a.notes, version)
        name = installer_name(version)
        size = os.path.getsize(a.installer)
        sha = make_feed.sha256_of(a.installer)
        feed = make_feed.make_feed(version, a.installer, notes, size, sha, a.valid_days)
        check_newer(feed_path, version, feed["expires"])
        # The feed the website serves is the other baseline, which a folder of the chain made anew does not hold: a
        # publication without either has nothing to compare with, and only a dry run goes on.
        local = published_version(feed_path)
        answered = True
        try:
            served, until = served_feed("Albireo-Training/%s" % version)
        except RuntimeError as e:
            served, until, answered = None, None, False
            if local is None and not a.dry_run:
                raise RuntimeError("%s, and the folder of the publication holds no feed: nothing tells which feed the "
                                   "installed copies hold; publish once the website answers" % e)
            if local is None:
                print("note: %s, and the folder of the publication holds no feed: nothing is compared, and a "
                      "publication would stop here" % e)
            else:
                print("note: %s; the feed of the folder alone is the baseline" % e)
        check_against(served, until, version, feed["expires"], "the website")
        first = local is None and served is None and answered
        stable = feed["channels"]["stable"]
        print("version %s of %s, installer of %d bytes, SHA-256 %s" % (version, stable["date"], size, sha))
        print("Albireo %s at least, interface of level %d; the copies take the feed for %d days" %
              (stable["min_albireo"], stable["integration"], a.valid_days))
        print("folder of the publication, %s: %s, feed.json, feed.json.sig" % (dist, name))
        if first:
            print("first version on the website: its publication turns the announcement of the website into the page "
                  "of the product")
        print("chain of the website, %s: %s" % (site, "left to the publisher (--deposit)" if a.deposit else
                                                "tools/site.sh status, then tools/site.sh publish --prune"))
        if a.dry_run:
            print("dry run: nothing written, nothing published")
            return 0
        if not a.key:
            raise RuntimeError("--key names the private key that signs the feed")
        signer = find_signer(a.sign)
        check_key(signer, a.key)
        os.makedirs(dist, exist_ok=True)
        left = write_release(a.installer, dist, name, sha, feed, signer, a.key)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as e:
        print("error: %s" % e, file=sys.stderr)
        return 1
    for other in left:
        print("removed from %s: %s" % (dist, other))
    check = "python3 %s --check" % shlex.quote(os.path.abspath(__file__))
    if site != os.path.realpath(os.path.expanduser(SITE)):
        check += " --site %s" % shlex.quote(site)
    # What remains to run once the files of the folder are written, after --deposit or a step that fails.
    remaining = "(cd %s && tools/site.sh publish --prune) && %s" % (shlex.quote(site), check)
    if a.deposit:
        print("the chain of the website publishes these files when it is run; the publication ends with: %s" %
              remaining)
        return 0
    try:
        site_chain(site, "status")
        site_chain(site, "publish", "--prune")
        remaining = check
        print()
        check_online(dist, a.wait)
    except (OSError, ValueError, KeyError, RuntimeError, http.client.HTTPException) as e:
        print("error: %s" % e, file=sys.stderr)
        print("the publication ends, once the cause is removed, with: %s" % remaining, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
