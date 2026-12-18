# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Writes the settings of the relay for the hosting (private/training-relay.php), mode 0600, from the
values of the operator, under Linux or in the file system of WSL (a folder of /mnt/c shows every file
in mode 0777, which the check of the secret files refuses):

    python3 make_settings.py --draw-secrets <folder>
        draws the password of the database (db.pass: 24 letters and digits, with a capital, a small
        letter and a digit, as the forms of the hostings accept) and the token of the counts of the
        operator (operator.token: 64 hexadecimal digits), each in a new file of mode 600, both or
        neither;
    python3 make_settings.py --out <folder>/training-relay.php --db-host <host> --db-name <name>
        --db-user <user> --db-password-file <file> --authority <public key in PEM> [--authority <...>]
        --operator-token-file <file> [--relay-name cydral-technology.eu] [--trust-forwarded-proto]
        [--master <fingerprint> ...]

The password of the database and the token of the operator are read from files of mode 600, so that
they stand on no command line and in no history; the settings keep the SHA-256 of the token alone.
Nothing is written in a folder of a repository of git (a folder .git above it), the settings keep
their name, which the .gitignore of the component and tools/check_secrets.py refuse, and an
authority that holds a private key is refused. The storage of the relay is the folder training-store
beside private/, resolved by PHP on the hosting. --trust-forwarded-proto serves a hosting whose front
server sets X-Forwarded-Proto itself and hands the requests to PHP without the scheme. --master names
the fingerprint of the identity of a master (64 hexadecimal digits, which the page Settings of its
window shows): the relay then creates the sessions of the infrastructures of the masters named alone.
The settings of a relay in place take the same line by hand:

    'masters' => ['<fingerprint>'],
"""
import argparse
import hashlib
import os
import re
import secrets
import stat
import string
import sys


def php_string(value):
    # A single-quoted string of PHP: only the backslash and the quote are special in it.
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def inside_repository(path):
    # A folder .git (or the file .git of a worktree) in the folder of path or above it, links resolved: the
    # answer of git itself would fail open on a repository of another account.
    folder = os.path.dirname(os.path.realpath(path))
    while True:
        if os.path.lexists(os.path.join(folder, ".git")):
            return True
        parent = os.path.dirname(folder)
        if parent == folder:
            return False
        folder = parent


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


def read_secret(path, what):
    if not os.path.isfile(path):
        raise SystemExit("%s: %s is no file" % (what, path))
    if on_windows_drive(path):
        raise SystemExit("%s: %s lies on a drive of Windows or a shared file system, whose rights do not keep it "
                         "private" % (what, path))
    # One descriptor, opened without following a link, is checked and read: no file takes its place meanwhile.
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0))
    except OSError as e:
        raise SystemExit("%s: %s cannot be opened (%s)" % (what, path, e))
    with os.fdopen(fd, "r", encoding="utf-8-sig") as f:
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise SystemExit("%s: %s is no file" % (what, path))
        if st.st_mode & 0o077:
            raise SystemExit("%s: the file %s can be read by other accounts (chmod 600 it)" % (what, path))
        if st.st_uid != os.geteuid():
            raise SystemExit("%s: the file %s belongs to another account" % (what, path))
        value = f.readline().rstrip("\r\n")
    if not value:
        raise SystemExit("%s: the file %s is empty" % (what, path))
    return value


def new_secret_file(path, value, written=None):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    if written is not None:
        written.append(path)
    with os.fdopen(fd, "w") as f:
        f.write(value + "\n")


def draw_secrets(folder):
    if not os.path.isdir(folder):
        raise SystemExit("--draw-secrets: %s is no folder" % folder)
    if inside_repository(os.path.join(folder, "db.pass")):
        raise SystemExit("--draw-secrets: the secrets stay outside every repository of git")
    if on_windows_drive(os.path.join(folder, "db.pass")):
        raise SystemExit("--draw-secrets: the secrets stay off the drives of Windows and the shared file systems, "
                         "whose rights do not keep a file private")
    names = [os.path.join(folder, n) for n in ("db.pass", "operator.token")]
    for name in names:
        if os.path.lexists(name):
            raise SystemExit("--draw-secrets: %s exists already; it is kept" % name)
    letters = string.ascii_letters + string.digits
    while True:
        password = "".join(secrets.choice(letters) for _ in range(24))
        if any(c.islower() for c in password) and any(c.isupper() for c in password) and \
                any(c.isdigit() for c in password):
            break
    written = []
    try:
        for name, value in zip(names, (password, secrets.token_hex(32))):
            new_secret_file(name, value, written)
    except OSError as e:
        for name in written:
            os.remove(name)
        raise SystemExit("--draw-secrets: %s; nothing is kept" % e)
    print("db.pass and operator.token written in %s (mode 600)" % folder)
    return 0


def main(argv):
    if os.name == "nt":
        raise SystemExit("make_settings.py runs under Linux or WSL, where the modes of its files hold")
    p = argparse.ArgumentParser(description="Writes private/training-relay.php for the hosting.")
    p.add_argument("--draw-secrets")
    p.add_argument("--out")
    p.add_argument("--db-host")
    p.add_argument("--db-port", type=int, default=3306)
    p.add_argument("--db-name")
    p.add_argument("--db-user")
    p.add_argument("--db-password-file")
    p.add_argument("--authority", action="append")
    p.add_argument("--operator-token-file")
    p.add_argument("--relay-name", default="cydral-technology.eu")
    p.add_argument("--trust-forwarded-proto", action="store_true")
    p.add_argument("--master", action="append", default=[])
    a = p.parse_args(argv[1:])
    if a.draw_secrets:
        return draw_secrets(a.draw_secrets)
    for name in ("out", "db_host", "db_name", "db_user", "db_password_file", "authority", "operator_token_file"):
        if not getattr(a, name):
            raise SystemExit("--%s is expected" % name.replace("_", "-"))

    checks = (("--db-host", a.db_host, r"[A-Za-z0-9.-]{1,253}"),
              ("--db-name", a.db_name, r"[A-Za-z0-9_-]{1,64}"),
              ("--db-user", a.db_user, r"[A-Za-z0-9_-]{1,64}"),
              ("--relay-name", a.relay_name, r"[A-Za-z0-9.\[\]:-]{1,253}"))
    for name, value, pattern in checks:
        if not re.fullmatch(pattern, value):
            raise SystemExit("%s: %s is not of the form %s" % (name, value, pattern))
    if not 0 < a.db_port < 65536:
        raise SystemExit("--db-port: a port is expected")
    for master in a.master:
        if not re.fullmatch(r"[0-9a-f]{64}", master):
            raise SystemExit("--master: %s is no fingerprint of 64 hexadecimal digits" % master)
    if os.path.basename(a.out) != "training-relay.php":
        raise SystemExit("--out: the settings keep the name training-relay.php, which no commit takes")
    if not os.path.isdir(os.path.dirname(os.path.abspath(a.out))):
        raise SystemExit("--out: the folder of %s does not exist" % a.out)
    if inside_repository(a.out):
        raise SystemExit("--out: the settings stay outside every repository of git")
    if on_windows_drive(a.out):
        raise SystemExit("--out: the settings hold the password of the database and stay off the drives of Windows "
                         "and the shared file systems, whose rights do not keep a file private")
    if os.path.lexists(a.out):
        raise SystemExit("--out: %s exists already; it is kept" % a.out)

    password = read_secret(a.db_password_file, "--db-password-file")
    token = read_secret(a.operator_token_file, "--operator-token-file")
    if not re.fullmatch(r"[0-9a-f]{64}", token):
        raise SystemExit("--operator-token-file: a token of 64 hexadecimal digits is expected")
    keys = []
    for path in a.authority:
        try:
            with open(path, "r", encoding="ascii") as f:
                pem = f.read(1 << 16)
        except (OSError, UnicodeDecodeError) as e:
            raise SystemExit("--authority: %s cannot be read (%s)" % (path, e))
        if "PRIVATE" in pem or "-----BEGIN PUBLIC KEY-----" not in pem:
            raise SystemExit("--authority: %s is no public key in PEM" % path)
        keys.append(pem.strip() + "\n")

    dsn = "mysql:host=%s;port=%d;dbname=%s;charset=utf8mb4" % (a.db_host, a.db_port, a.db_name)
    lines = [
        "<?php",
        "// The settings of the relay of Albireo-Training on the hosting, written by make_settings.py. They live",
        "// outside the root of the website, read by the account of the website alone (mode 0600).",
        "return [",
        "    'dsn' => %s," % php_string(dsn),
        "    'user' => %s," % php_string(a.db_user),
        "    'password' => %s," % php_string(password),
        "    'migrate' => true,",
        "    'storage' => __DIR__ . '/../training-store',",
        "    'require_grant' => true,",
        "    'relay_name' => %s," % php_string(a.relay_name),
        "    'authority_keys' => [",
    ]
    lines += ["        %s," % php_string(k) for k in keys]
    lines += [
        "    ],",
        "    'revoked_grants' => [],",
        "    'banned_installations' => [],",
        "    'masters' => [%s]," % ", ".join(php_string(m) for m in a.master),
        "    'operator_token_hash' => %s," % php_string(hashlib.sha256(token.encode()).hexdigest()),
        "    'require_https' => true,",
        "    'trust_forwarded_proto' => %s," % ("true" if a.trust_forwarded_proto else "false"),
        "    'loopback_without_https' => false,",
        "];",
        "",
    ]
    fd = os.open(a.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("%s written (mode 600): put it in private/ beside www/ on the hosting" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
