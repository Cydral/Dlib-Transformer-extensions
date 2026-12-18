# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Refuses a commit that would carry a secret: run before every commit to GitHub, on the files the
commit takes.

    python3 check_secrets.py <file> [<file>...]     the files given, as they are on disk
    python3 check_secrets.py --staged               what the next commit of the repository of the
                                                    current folder takes: the staged content of
                                                    each staged file, read from the index

A secret is what would open the security of Albireo-Training (keys of an operator, of a feed, of an
installation or of a session, tokens, grants), of the repository, or of the website and its hosting
(passwords of a database, credentials of the hosting, of its transfers or of its programming
interface). The check refuses:
    - files that hold keys or credentials by their name: *.pem, *.key, *.crt and *.cer unless they
      hold public keys or certificates alone, *.p12, *.pfx, *.ppk, *.p8, *.jks, *.keystore, *.kdbx,
      *.token, *.pass, .env and *.env with their variants (.env.local, but not .env.example), id_rsa,
      id_ecdsa, id_ed25519, admin.token, training-relay.php and its copies (the settings of the relay,
      which live on the hosting alone), .netrc, .pgpass, the sites of FileZilla (sitemanager.xml,
      recentservers.xml) and of WinSCP (WinSCP.ini), a SQLite database;
    - a private key in PEM or OpenSSH form, whatever follows its first line (a string of a program,
      escaped line ends), a block of a private PGP key, the base64 body of a private key without its
      armour (EC, RSA, Ed25519, OpenSSH), and a private key in DER whatever the name of its file;
    - tokens of GitHub, of AWS, of Slack and of Google, and a grant of the operator of the relay
      (core/grant.h);
    - credentials in an address (scheme://user:password@host) and in the options of curl, wget and
      lftp (-u user:password), of mysql, mysqldump and mariadb (-p<password>, --password=...), of
      sshpass (-p), and in ConvertTo-SecureString -AsPlainText;
    - a password, a secret, a token or a key given a literal value: in a configuration (PHP, JSON,
      YAML, INI, CNF, XML, shell, PowerShell, batch, TOML, properties, SQL, .htaccess, CMake, *.in)
      every such literal and every literal given to a variable named for a password, a constant of
      PHP (define), the password of a PDO, of a connection string, of an element (<Pass>,
      <Password>), of SetEnv and of set() of CMake; the password of a user of SQL (IDENTIFIED BY) in
      a configuration, a script or the documentation; in any other file a quoted name of a password
      given a quoted value by => (the settings of the relay copied under another name);
      in a script or a program every literal given to a variable named for a password, and a literal
      long and varied enough to be a key; unless the value is a
      placeholder ("change me",
      "<...>", empty, a boolean), a variable ($name, ${name}, %name%), a small number, a value of the
      tests made of one short pattern repeated three times or more, or the name says it is public.
Credentials in an address that names a host reserved for examples (example.org, .test, .invalid,
localhost, the blocks of documentation), and in the sources of the tests (a folder tests or test,
a file test_*) a host of one label or of a private domain, are samples of the tests. The
documentation (*.md) is read with the patterns of the configurations that its blocks of code
quote, every literal given to a name of a password counting there, in a folder of the tests as
well; a bundle a tool wrote (*.min.js, *.bundle.js, *-bundle.js) names fields of forms, and its
literals given to a name of a password count only when they look like keys. A line that holds
"check_secrets: test value" waives itself and the next one, which the commit then shows to its
reviewer.
Text in UTF-8 and in UTF-16, with or without its byte order mark, is read; other files with a zero
byte in their first 8 KiB are binary (models, images, archives) and skipped, a private key in DER
aside. Each finding names its file and line,
never the value. Exit code: 0 when nothing is found, 1 when something is, 2 for a misuse.
"""
import base64
import binascii
import bz2
import gzip
import io
import json
import lzma
import math
import os
import re
import subprocess
import sys
import tarfile
import zipfile
import zlib

KEY_FILES = re.compile(r"\.(pem|key|crt|cer)$", re.IGNORECASE)
FORBIDDEN_NAMES = re.compile(
    r"(^|[/!])(admin\.token|id_rsa|id_ecdsa|id_ed25519|\.netrc|_netrc|\.pgpass|"
    r"sitemanager\.xml|recentservers\.xml|filezilla\.xml|winscp\.ini)$|"
    r"(^|[/!])training-relay\.php[^/!]*$|"
    r"(^|[/!])\.env(\.(?!(example|sample|template|dist)$)[^/!]+)?$|(^|[/!])[^/!]+\.env$|"
    r"(^|[/!])env(\.(local|dev|development|prod|production|staging|stage|test|testing|ci|qa|uat|preprod|live|"
    r"release))?$|"
    r"\.(p12|pfx|ppk|p8|jks|keystore|kdbx|token|pass|sqlite|sqlite3|db)$",
    re.IGNORECASE)

# The first line of a private key: the class of its words keeps the pattern from finding itself here.
PRIVATE_KEY = re.compile(r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY( BLOCK)?-----")
# The DER of a private key in base64 without its armour: SEC1 and PKCS#8 of P-256, PKCS#1 and PKCS#8 of RSA,
# PKCS#8 of Ed25519, followed by its body, on one long line or continued on the next one.
BARE_KEY = re.compile(r"(MHcCAQEE|MIGkAgEBBD|MIHcAgEBBE|MIGHAgEAMBMG|MIG2AgEAMBAG|MIHuAgEAMBAG|"
                      r"MII[A-Za-z0-9+/]{3}IBADANBgkqhkiG9w0BAQEFAASC|MII[A-Za-z0-9+/]{3}IBAAKC(AQEA|AYEA|AgEA)|"
                      r"MC4CAQAwBQYDK2Vw|b3BlbnNzaC1rZXktdjE)[A-Za-z0-9+/]{20,}")
# The DER of a private key: a sequence that begins with the version of a key (0 or 1), as PKCS#1, PKCS#8 and
# SEC1 write it; a certificate begins with a second sequence.
DER_KEY = re.compile(rb"^\x30(\x82..|\x81.|[\x20-\x7f])\x02\x01[\x00\x01](\x02|\x30|\x04)", re.DOTALL)
# A bundle of PKCS#12 (version 3), its length definite or not, and a private key of PKCS#8 encrypted under PBES1,
# PBES2 or a scheme of PKCS#12 (0.12.0).
PKCS12 = re.compile(rb"^\x30(\x82..|\x83...|\x81.|\x80)\x02\x01\x03\x30", re.DOTALL)
ENCRYPTED_KEY = re.compile(rb"^\x30(\x82..|\x81.|\x80)\x30(\x82..|\x81.|[\x0b-\x7f]|\x80)\x06"
                           rb"(\x09\x2a\x86\x48\x86\xf7\x0d\x01\x05[\x01-\x0d]|"
                           rb"\x0a\x2a\x86\x48\x86\xf7\x0d\x01\x0c\x01[\x01-\x06])", re.DOTALL)
# The head of a blob that DPAPI sealed, in bytes, in base64, in base64 after the mark "DPAPI" that a browser writes,
# and in the hexadecimal of ConvertFrom-SecureString.
DPAPI = bytes.fromhex("01000000d08c9ddf" + "0115d1118c7a00c04fc297eb")
DPAPI_TEXT = re.compile("AQAAANCMnd8BFdER" + "jHoAwE/Cl+|RFBBUEkBAAAA0Iyd" + "3wEV0RGMegDAT8KX6|" +
                        "01000000d08c9ddf" + "0115d1118c7a00c04fc297eb", re.IGNORECASE)
# A long run of base64, decoded to look for a private key anywhere in it (0.12.0), and a line of base64 alone that
# begins or continues such a run over several lines, as base64 writes it in lines of 64 or 76 characters.
BASE64_RUN = re.compile(r"[A-Za-z0-9+/]{100,}={0,2}")
BASE64_LINE = re.compile(r"[A-Za-z0-9+/]{16,}={0,2}")
# A key in JWK, in JSON or written as an object of a script: its type and one of its private members (0.12.0).
JWK_TYPE = re.compile(r"""\bkty['"]?\s*[:=]\s*['"](RSA|EC|OKP|oct)['"]""")
JWK_PRIVATE = re.compile(r"""(?<![A-Za-z0-9_])['"]?(d|k|p|q|dp|dq|qi)['"]?\s*[:=]\s*['"][A-Za-z0-9_-]{22,}['"]""")
TOKENS = [
    ("a token of GitHub", re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("a key of AWS", re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("a token of Slack", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("a key of Google", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("a grant of the operator of the relay", re.compile(r"\beyJ2ZXJzaW9uIjox[A-Za-z0-9_-]{40,}\.[A-Za-z0-9_-]{40,}")),
    ("a key of PuTTY", re.compile(r"PuTTY-User-Key-File-\d+:")),
    ("a token of Hugging Face", re.compile(r"\bhf_[A-Za-z0-9]{30,}")),
    ("a key of an API of language models", re.compile(r"\bsk-ant-[A-Za-z0-9_-]{20,}")),
    ("a key of an API of language models", re.compile(r"\bsk-(proj-|svcacct-|admin-)?[A-Za-z0-9_]{20,}")),
    ("a key of Stripe", re.compile(r"\b(sk|rk)_(live|test)_[A-Za-z0-9]{20,}")),
    ("a key of an account of Azure Storage", re.compile(r"\bAccountKey=[A-Za-z0-9+/]{40,}")),
]
# A credential in a header of authorization, outside the sources of the tests, which write samples of headers.
AUTHORIZATION = re.compile(r"\bAuthorization['\"]?\s*[:=,]\s*['\"]?(Bearer|Basic|Token)\s+"
                           r"(?P<value>[A-Za-z0-9._~+/-]{16,}=*)", re.IGNORECASE)
# The tokens of the component in the headers that carry them, and a token named for its operator (0.12.0).
HEADER_TOKEN = re.compile(r"\bX-(Training-(Token|Operator)|Albireo-Admin|Pseudalis-Admin)['\"]?\s*[:=,]\s*['\"]?"
                          r"(?P<value>[0-9a-f]{32,})", re.IGNORECASE)
OPERATOR_TOKEN = re.compile(r"\boperator(_?token)?['\"]?\s*(=>|:|=)\s*['\"](?P<value>[0-9a-f]{32,})['\"]",
                            re.IGNORECASE)
# Every character of a password but the delimiters of an address may stand in it (RFC 3986).
ADDRESS_CREDENTIALS = re.compile(r"\b[a-z][a-z0-9+._-]{0,31}://(?P<user>[^\s:@/'\"<>\[\]]+):"
                                 r"(?P<value>[^\s@/'\"<>\[\]]+)@", re.IGNORECASE)
OPTION_CREDENTIALS = re.compile(r"\b(curl|wget|lftp)\b[^\n]*?\s(-u\s*|--user(\s+|=))['\"]?(?P<user>[^\s:,'\"]+)[:,]"
                                r"(?P<value>[^\s'\"]+)")
# A password in the options of a command: the -p option of mysql, mysqldump and mariadb, the --password= option,
# the -p option of sshpass, ConvertTo-SecureString -AsPlainText.
COMMAND_PASSWORDS = [
    re.compile(r"\b(mysql|mysqldump|mariadb|mariadb-dump|mysqladmin)\b[^\n]*?\s-p['\"]?(?P<value>[^\s'\"]+)"),
    re.compile(r"--password=['\"]?(?P<value>[^\s'\"]+)"),
    re.compile(r"\bsshpass\b[^\n]*?\s-p\s*['\"]?(?P<value>[^\s'\"]+)"),
    re.compile(r"ConvertTo-SecureString\s+(-String\s+)?['\"](?P<value>[^'\"]+)['\"]", re.IGNORECASE),
]

# Names whose literal value is a secret, in the assignments of configurations and programs.
SECRET_NAME = r"(password|passwd|passphrase|pwd|secret|token|api_?key|access_?key|private_?key|client_?secret|" \
              r"application_?key|application_?secret|consumer_?key|auth_?key|(pass|mdp)(?![A-Za-z]))"
# The names of a password, whose every literal counts in a configuration or a script of deployment.
PASSWORD_NAME = re.compile(r"(password|passwd|passphrase|pwd|(pass|mdp)(?![A-Za-z]))", re.IGNORECASE)
# A quoted name given a quoted value: PHP arrays, JSON, YAML and the dictionaries of scripts.
QUOTED = re.compile(r"""['"](?P<name>[A-Za-z_-]*%s[A-Za-z_-]*)['"]\s*(=>|:)\s*['"](?P<value>[^'"\n]*)['"]"""
                    % SECRET_NAME, re.IGNORECASE)
# The same pair given by => alone, as an array of PHP writes it: a ternary of C or JavaScript is no pair.
QUOTED_ARROW = re.compile(r"""['"](?P<name>[A-Za-z_-]*%s[A-Za-z_-]*)['"]\s*=>\s*['"](?P<value>[^'"\n]*)['"]"""
                          % SECRET_NAME, re.IGNORECASE)
# The same pair given by a subscript, an initializer of C++, the fallback of an array of PHP and a mapping of YAML
# written on one line (0.12.0).
SUBSCRIPT = re.compile(r"""\[\s*['"](?P<name>[A-Za-z_-]*%s[A-Za-z_-]*)['"]\s*\]\s*=\s*['"](?P<value>[^'"\n]*)['"]"""
                       % SECRET_NAME, re.IGNORECASE)
BRACE_PAIR = re.compile(r"""\{\s*['"](?P<name>[A-Za-z_-]*%s[A-Za-z_-]*)['"]\s*,\s*['"](?P<value>[^'"\n]*)['"]"""
                        % SECRET_NAME, re.IGNORECASE)
ARROW_FALLBACK = re.compile(r"""['"](?P<name>[A-Za-z_-]*%s[A-Za-z_-]*)['"]\s*=>[^,\n]*\?:\s*['"](?P<value>[^'"\n]*)['"]"""
                            % SECRET_NAME, re.IGNORECASE)
YAML_FLOW = re.compile(r"""[{,]\s*(?P<name>[A-Za-z_-]*%s[A-Za-z_-]*)\s*:\s*['"]?(?P<value>[^,}'"\s]+)"""
                       % SECRET_NAME, re.IGNORECASE)
# A name given a value at the start of a line: shell, INI and the settings of a service.
SETTING = re.compile(r"""^\s*(export\s+)?(?P<name>[A-Za-z_-]*%s[A-Za-z_-]*)\s*[=:]\s*"""
                     r"""['"]?(?P<value>[^'"\s#;]+)['"]?\s*$""" % SECRET_NAME, re.IGNORECASE)
# A variable of a program assigned a quoted literal: C, C++, Python, PowerShell.
LITERAL = re.compile(r"""(?<![A-Za-z0-9_"'])(?P<name>[A-Za-z_$]*%s[A-Za-z_]*)\s*=\s*['"](?P<value>[^'"\n]*)['"]"""
                     % SECRET_NAME, re.IGNORECASE)
CONFIGURATIONS = (".php", ".json", ".yml", ".yaml", ".ini", ".cfg", ".conf", ".cnf", ".sh", ".env", ".toml",
                  ".xml", ".config", ".properties", ".ps1", ".psm1", ".bat", ".cmd", ".sql", ".htaccess",
                  ".cmake", ".in", "cmakelists.txt")
# A password in a connection string (Password=...;) or an element (<Pass>...</Pass>) of a configuration.
CONNECTION = re.compile(r"(?<![A-Za-z0-9_])(?P<name>password|pwd)\s*=\s*(?P<value>[^;\"'\s<>]+)", re.IGNORECASE)
ELEMENT = re.compile(r"<(?P<name>pass|password|passwd|secret|token)\b[^>]*>(?P<value>[^<]+)</", re.IGNORECASE)
# A constant of PHP named for a secret, and the password given to a PDO.
DEFINE = re.compile(r"""define\(\s*['"](?P<name>[A-Za-z_]*%s[A-Za-z_]*)['"]\s*,\s*['"](?P<value>[^'"\n]*)['"]"""
                    % SECRET_NAME, re.IGNORECASE)
PDO = re.compile(r"""new\s+PDO\s*\([^,()]+,\s*['"][^'"]*['"]\s*,\s*['"](?P<value>[^'"\n]+)['"]""")
# The password of a user of a database in SQL, in any file.
IDENTIFIED = re.compile(r"""IDENTIFIED\s+(?:WITH\s+\S+\s+)?BY\s+(?:PASSWORD\s+)?['"](?P<value>[^'"\n]*)['"]""",
                        re.IGNORECASE)
# An environment variable of Apache, and a variable of CMake, named for a secret.
SETENV = re.compile(r"""^\s*SetEnv(?:If\S*\s+\S+\s+\S+)?\s+(?P<name>[A-Za-z_]*%s[A-Za-z_]*)\s+"""
                    r"""(?P<quote>['"])?(?P<value>(?(quote)[^'"\n]*|\S+))""" % SECRET_NAME, re.IGNORECASE)
CMAKE_SET = re.compile(r"""\bset\s*\(\s*(?P<name>[A-Za-z_]*%s[A-Za-z_]*)\s+"""
                       r"""(?P<quote>['"])?(?P<value>(?(quote)[^'"\n]*|[^\s)]+))""" % SECRET_NAME, re.IGNORECASE)
SCRIPTS = (".py", ".js")
PLACEHOLDERS = {"", "change me", "changeme", "xxx", "none", "null", "secret", "password", "token", "true", "false",
                "yes", "no", "on", "off"}


def repeated(value):
    # A value of the tests: one pattern of at most 16 characters repeated three times or more, whole.
    for size in range(1, 17):
        if len(value) % size == 0 and len(value) // size >= 3 and value == value[:size] * (len(value) // size):
            return True
    return False


def placeholder(value):
    v = value.strip()
    return (v.lower() in PLACEHOLDERS or (v.startswith("<") and v.endswith(">")) or v.startswith("$") or
            (v.startswith("%") and v.endswith("%")) or repeated(v) or re.fullmatch(r"\d{1,7}", v) is not None or
            re.fullmatch(r"[\W_]+", v) is not None)


def entropy(value):
    counts = {}
    for c in value:
        counts[c] = counts.get(c, 0) + 1
    return -sum(n / len(value) * math.log2(n / len(value)) for n in counts.values()) if value else 0.0


def key_body_follows(rest, following):
    """
    Whether the body of a key follows its first line: the next line that holds something, its quotes,
    spaces, separators of strings and escaped line ends taken away and the headers of an encrypted key
    passed, is made of 32 characters of base64 or more. The first line alone, as the constants of a
    library of cryptography write it, is no key.
    """
    joined = (rest + "\n" + "\n".join(following)).replace("\\r", "").replace("\\t", "")
    for candidate in joined.replace("\\n", "\n").split("\n"):
        stripped = re.sub(r"""[\s"'`,;.()\\]""", "", candidate)
        if not stripped or stripped.startswith(("Proc-Type:", "DEK-Info:")):
            continue
        return re.fullmatch(r"[A-Za-z0-9+/=]{32,}", stripped) is not None
    return False


RESERVED_HOSTS = re.compile(r"^(localhost|example\.(com|org|net)|.*\.(example|test|invalid|localhost)|"
                            r".*\.example\.(com|org|net)|127\.\d+\.\d+\.\d+|192\.0\.2\.\d+|198\.51\.100\.\d+|"
                            r"203\.0\.113\.\d+)$", re.IGNORECASE)


def reserved_host(line, at, test_source):
    """
    Whether the address of a credential found at offset at names a host that no service holds: the names
    and blocks reserved for examples and documentation (RFC 2606, 6761 and 5737), and in a source of the
    tests also a name of one label or of a private domain (.internal, .local), which samples of the tests
    write.
    """
    m = re.compile(r"@(?P<host>[A-Za-z0-9.-]+)").search(line, at) or \
        re.compile(r"://(?:[^/\s@]*@)?(?P<host>[A-Za-z0-9.-]+)").search(line, at)
    if not m:
        return test_source
    host = m.group("host").rstrip(".").lower()
    return bool(RESERVED_HOSTS.match(host)) or (test_source and ("." not in host or
                                                                  host.endswith((".internal", ".local"))))


def decode(data):
    # The text of a file, or None for a binary one; UTF-16 without its mark shows a zero byte in every pair.
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    head = data[:8192]
    if b"\0" in head:
        even, odd = head[0::2], head[1::2]
        if len(head) >= 16 and odd.count(0) > 0.9 * len(odd) and even.count(0) < 0.1 * len(even):
            return data.decode("utf-16-le", errors="replace")
        if len(head) >= 16 and even.count(0) > 0.9 * len(even) and odd.count(0) < 0.1 * len(odd):
            return data.decode("utf-16-be", errors="replace")
        return None
    return data.decode("utf-8", errors="replace")


# What the check reads of an archive or a compressed file, and of everything inside it, from one file of the commit.
BUDGET = 64 << 20
MEMBERS = 1000
# The first bytes of the archives and compressed files that hold no zero byte of their own, which a file of text
# could not begin with: ZIP, gzip, xz, 7-Zip, Zstandard, RAR, compress (.Z) and LZ4.
ARCHIVE_MAGIC = (b"PK\x03\x04", b"\x1f\x8b", b"\xfd7zXZ", b"7z\xbc\xaf\x27\x1c", b"\x28\xb5\x2f\xfd",
                 b"Rar!\x1a\x07", b"\x1f\x9d", b"\x04\x22\x4d\x18")


def zip_entries(data):
    """
    The count of entries that the end record of a ZIP announces, read before the directory is parsed; -1 when the
    record cannot be read, or announces a directory larger than 1,000 entries of 2 KiB would hold.
    """
    at = data.rfind(b"PK\x05\x06", max(0, len(data) - 65558))
    if at < 0 or len(data) < at + 22:
        return -1
    if int.from_bytes(data[at + 12:at + 16], "little") > MEMBERS * 2048:
        return -1
    return int.from_bytes(data[at + 10:at + 12], "little")


def check_archive(path, data, findings, depth, budget):
    """
    The members of a ZIP archive, read as files of their own (0.12.0): 1,000 members at most, and what they hold
    within the budget of the file the commit takes. An archive the check cannot read whole, a corrupted member
    included, is a finding: nothing in it is known to be free of secrets.
    """
    try:
        if not 0 <= zip_entries(data) <= MEMBERS:
            findings.append("%s: an archive of more members than the check reads" % path)
            return
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            members = z.infolist()
            if len(members) > MEMBERS:
                findings.append("%s: an archive of more members than the check reads" % path)
                return
            for info in members:
                if info.is_dir():
                    continue
                # The decompressors of bzip2 and LZMA of zipfile read a member whole, whatever it declares.
                if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
                    findings.append("%s!%s: a member compressed in a way the check does not read" %
                                    (path, info.filename))
                    return
                if info.file_size > budget[0]:
                    findings.append("%s: an archive larger than the check reads" % path)
                    return
                content = z.read(info)
                budget[0] -= len(content)
                check_content(path + "!" + info.filename, content, findings, depth + 1, budget)
    except Exception:
        findings.append("%s: an archive the check cannot read" % path)


def inflate(data, budget):
    """
    What a file compressed by gzip, bzip2, xz or LZMA holds, every stream of it, within the budget; None beyond
    it. Raises what the decompressors raise for a damaged file.
    """
    plain, rest = b"", data
    while rest:
        if rest.startswith(b"\x1f\x8b"):
            d = zlib.decompressobj(16 + zlib.MAX_WBITS)
        elif rest.startswith(b"BZh"):
            d = bz2.BZ2Decompressor()
        else:
            d = lzma.LZMADecompressor()
        piece = d.decompress(rest, budget[0] - len(plain) + 1)
        plain += piece
        if len(plain) > budget[0]:
            return None
        rest = d.unused_data if getattr(d, "eof", True) else b""
        rest = rest.lstrip(b"\0")
    budget[0] -= len(plain)
    return plain


def compressed_name(path):
    # The name of the file a compressed file holds: its own without the suffix of its compression.
    base = re.split(r"[/!]", path)[-1]
    inner = re.sub(r"\.(gz|gzip|bz2|xz|lzma|z)$", "", base, flags=re.IGNORECASE)
    return inner if inner != base else "content"


def check_compressed(path, data, findings, depth, budget):
    """
    A tar archive, compressed or not, and a file compressed by gzip, bzip2, xz or LZMA (0.12.0): their members, or
    the file they hold under its own name, read as files of their own within the budget of the file the commit
    takes, 1,000 members at most. Any failure is a finding.
    """
    try:
        try:
            archive = tarfile.open(fileobj=io.BytesIO(data), mode="r:*", ignore_zeros=True)
        except tarfile.ReadError:
            archive = None
        if archive is not None:
            with archive:
                count = 0
                member = archive.next()
                while member is not None:
                    count += 1
                    if count > MEMBERS or member.size > budget[0]:
                        findings.append("%s: an archive larger than the check reads" % path)
                        return
                    # A member of an unknown type is a file for GNU tar, which also skips to the next valid header.
                    if member.isreg() or member.type not in tarfile.SUPPORTED_TYPES:
                        content = archive.extractfile(member).read()
                        budget[0] -= len(content)
                        check_content(path + "!" + member.name, content, findings, depth + 1, budget)
                    member = archive.next()
            return
        plain = inflate(data, budget)
        if plain is None:
            findings.append("%s: a compressed file larger than the check reads" % path)
            return
        check_content(path + "!" + compressed_name(path), plain, findings, depth + 1, budget)
    except Exception:
        findings.append("%s: a compressed file the check cannot read" % path)


def embedded_offset(data):
    """
    Where an archive or a compressed file begins after a prefix of text, at the start of a line, as a script that
    installs carries it (gzip, xz, bzip2 or tar); -1 when none does.
    """
    starts = [data.find(m) for m in (b"\n\x1f\x8b\x08", b"\n\xfd7zXZ\x00")]
    m = re.search(rb"\nBZh[1-9]1AY&SY", data)
    starts.append(m.start() if m else -1)
    for found in re.finditer(rb"ustar", data):
        if found.start() >= 258 and data[found.start() - 258:found.start() - 257] == b"\n":
            starts.append(found.start() - 258)
            break
    starts = [s for s in starts if s >= 0]
    return min(starts) + 1 if starts else -1


def check_embedded(path, data, findings, depth, budget):
    """
    Archives and compressed files, at the start of a file or after a prefix, as a self-extracting program or a
    script carries them, read to two levels; the archives the check cannot read are findings.
    """
    if data.startswith((b"7z\xbc\xaf\x27\x1c", b"\x28\xb5\x2f\xfd", b"Rar!\x1a\x07", b"\x1f\x9d",
                        b"\x04\x22\x4d\x18", b"LZIP", b"MSCF", b"!<arch>\n", b"\xc7\x71", b"\x71\xc7",
                        b"070701", b"070702", b"070707")):
        findings.append("%s: an archive the check cannot read" % path)
        return
    zipped = data.startswith(b"PK\x03\x04") or zipfile.is_zipfile(io.BytesIO(data))
    packed = data.startswith((b"\x1f\x8b", b"BZh", b"\xfd7zXZ\x00", b"\x5d\x00\x00")) or \
        data[257:262] == b"ustar"
    after = -1 if zipped or packed else embedded_offset(data)
    if zipped or packed or after >= 0:
        if depth >= 2:
            findings.append("%s: an archive nested deeper than the check reads" % path)
        elif zipped:
            check_archive(path, data, findings, depth, budget)
        elif packed:
            check_compressed(path, data, findings, depth, budget)
        else:
            check_compressed(path, data[after:], findings, depth, budget)
        return
    if depth < 2 and len(data) >= 512:
        try:
            tar = tarfile.is_tarfile(io.BytesIO(data))
        except Exception:
            findings.append("%s: an archive the check cannot read" % path)
            return
        if tar:
            check_compressed(path, data, findings, depth, budget)


def key_in_base64(run):
    """
    Whether a run of base64 holds a private key: its armour anywhere in it (a key alone, a certificate followed by
    its key, the attributes of a bag before it), or the DER of a key, of a store of PKCS#12 or of an encrypted key
    at its start; the first MiB of the run decoded.
    """
    run = run[:1 << 20]
    run = run[:len(run) - len(run) % 4]
    try:
        decoded = base64.b64decode(run)
    except (binascii.Error, ValueError):
        return False
    return bool(PRIVATE_KEY.search(decoded.decode("latin-1")) or DER_KEY.match(decoded[:16]) or
                PKCS12.match(decoded[:16]) or ENCRYPTED_KEY.match(decoded[:32]))


BASE64_HINT = re.compile(r"[A-Za-z0-9+/]{16}")


def base64_part(line):
    # What a line holds of base64: its escaped line ends, operators of concatenation, quotes and separators away;
    # nothing for a line without 16 characters of base64 in a row.
    if not BASE64_HINT.search(line):
        return ""
    s = re.sub(r"\\[nr]", "", line)
    s = re.sub(r"""["'`]\s*[.+]\s*["'`]""", "", s)
    s = re.sub(r"""^\s*[.+]\s*(?=["'`])""", "", s)
    s = re.sub(r"""(?<=["'`])\s*[.+]\s*$""", "", s)
    return re.sub(r"""[\s"'`,;\\]""", "", s)


def armour_in_base64(part):
    # A private key in a run of base64 written on one line (base64_part() of the line).
    return len(part) >= 100 and any(key_in_base64(m.group(0)) for m in BASE64_RUN.finditer(part))


TAIL = re.compile(r"(?<![A-Za-z0-9+/])[A-Za-z0-9+/]{16,}={0,2}$")


def keys_in_base64_lines(parts):
    """
    The first line of each run of base64 written over two lines or more that holds a private key: base64, openssl
    and the libraries write such runs in lines of 64 or 76 characters, and a configuration or a script may open the
    first one after a name (key: LS0t...) and join them with operators. A run is read again without its first
    lines, three at most, which may be words of a sentence written in the letters of base64. A run on one line is
    read by armour_in_base64().
    """
    found, state = [], {"run": "", "first": 0, "sizes": []}

    def close():
        run, sizes = state["run"], state["sizes"]
        offset = 0
        for skipped in range(min(4, len(sizes) - 1)):
            if len(run) - offset < 100:
                break
            if key_in_base64(run[offset:]):
                found.append(state["first"] + skipped)
                break
            offset += sizes[skipped]
        state.update(run="", sizes=[])

    for number, stripped in enumerate(parts + [""], 1):
        if state["run"] and BASE64_LINE.fullmatch(stripped) and len(state["run"]) < (1 << 20):
            state["run"] += stripped
            state["sizes"].append(len(stripped))
        else:
            close()
            tail = TAIL.search(stripped)
            if tail:
                state.update(run=tail.group(0), first=number, sizes=[len(tail.group(0))])
        if state["run"].endswith("="):
            close()
    return found


def lone_value(name, text):
    # A file that holds one value alone, as the tools write a token or a password (0.12.0).
    stripped = text.strip()
    if not stripped or "\n" in stripped:
        return None
    if re.fullmatch(r"[0-9a-fA-F]{64}", stripped):
        # A digest kept in a file named for it, by a word of its name.
        if re.search(r"(^|[._-])(sha\d*|sha\d*sums?|md5|checksums?|sums?|hash(es)?|digests?)([._-]|$)",
                     os.path.basename(name.lower())):
            return None
        return "a token of 64 hexadecimal digits alone"
    # Letters of both cases and digits, as a drawn password, and not an identifier of capitalized words and numbers.
    if re.fullmatch(r"[A-Za-z0-9+/=_-]{20,64}", stripped) and re.search(r"[a-z]", stripped) and \
            re.search(r"[A-Z]", stripped) and re.search(r"[0-9]", stripped) and not placeholder(stripped) and \
            not re.fullmatch(r"([A-Z][a-z]{2,}|[0-9]{2,})+", stripped):
        return "a secret value alone"
    return None


def check_content(path, data, findings, depth=0, budget=None):
    if budget is None:
        budget = [BUDGET]
    name = path.replace("\\", "/")
    if FORBIDDEN_NAMES.search(name):
        findings.append("%s: a file of keys, credentials or data by its name" % path)
        return
    # The forms of DER and the blobs of DPAPI are read in every file: one whose first bytes hold no zero byte
    # would otherwise pass for text (0.12.0).
    if DER_KEY.match(data[:16]):
        findings.append("%s: a private key in DER" % path)
    elif PKCS12.match(data[:16]):
        findings.append("%s: a bundle of PKCS#12" % path)
    elif ENCRYPTED_KEY.match(data[:32]):
        findings.append("%s: an encrypted private key in DER" % path)
    if DPAPI in data[:4096]:
        findings.append("%s: a blob that DPAPI sealed" % path)
    text = decode(data)
    if text is None:
        check_embedded(path, data, findings, depth, budget)
        return
    # An archive whose first bytes hold no zero byte, and a script that carries an archive after its text, as the
    # installers made of a shell script do.
    if data.startswith(ARCHIVE_MAGIC) or re.match(rb"BZh[1-9]1AY&SY", data[:10]) or \
            (len(data) > 8192 and (embedded_offset(data) >= 0 or zipfile.is_zipfile(io.BytesIO(data)))):
        check_embedded(path, data, findings, depth, budget)
    lone = lone_value(name, text)
    if lone:
        findings.append("%s: %s" % (path, lone))
    if JWK_TYPE.search(text) and JWK_PRIVATE.search(text):
        findings.append("%s: a private key in JWK" % path)
    if name.lower().endswith(".ipynb") and depth < 2:
        # The cells of a notebook, read as the script they are.
        try:
            notebook = json.loads(text)
            sources = []
            for cell in notebook.get("cells", []) if isinstance(notebook, dict) else []:
                source = cell.get("source", "") if isinstance(cell, dict) else ""
                sources.append("".join(source) if isinstance(source, list) else str(source))
            check_content(path + "!cells.py", "\n".join(sources).encode("utf-8"), findings, depth + 1, budget)
        except Exception:
            findings.append("%s: a notebook the check cannot read" % path)
    if KEY_FILES.search(name) and not re.search(r"-----BEGIN (PUBLIC KEY|CERTIFICATE)-----", text):
        findings.append("%s: a file of keys that holds no public key" % path)
    # The sources of the tests, in a folder of tests or named test_*, write samples.
    test_source = bool(re.search(r"(^|/)(tests?/|test_[^/]*$)", name)) or name.endswith("_abstract.h")
    configuration = name.lower().endswith(CONFIGURATIONS)
    script = name.lower().endswith(SCRIPTS)
    # The documentation quotes configurations and scripts in its blocks of code: it is read with their patterns.
    documentation = name.lower().endswith(".md")
    # A bundle a tool wrote (minified scripts of a library) names fields of forms, not secrets.
    bundle = name.lower().endswith((".min.js", "-bundle.js", ".bundle.js"))
    patterns = [LITERAL] + ([QUOTED, SETTING, CONNECTION, ELEMENT, DEFINE, SETENV, CMAKE_SET]
                            if configuration or documentation else
                            [QUOTED] if script else [QUOTED_ARROW] if not test_source else [])
    if not test_source:
        patterns += [SUBSCRIPT, BRACE_PAIR]
    if name.lower().endswith(".php"):
        patterns.append(ARROW_FALLBACK)
    if name.lower().endswith((".yml", ".yaml")):
        patterns.append(YAML_FLOW)
    lines = text.splitlines()
    # A line that says "check_secrets: test value" waives itself and the next line, a choice the commit shows.
    waived = set()
    for number, line in enumerate(lines, 1):
        if "check_secrets: test value" in line:
            waived.update((number, number + 1))
    parts = [base64_part(line) for line in lines]
    for number in keys_in_base64_lines(parts):
        if number not in waived:
            findings.append("%s:%d: a private key in base64" % (path, number))
    for number, line in enumerate(lines, 1):
        if number in waived:
            continue
        for m in PRIVATE_KEY.finditer(line):
            if key_body_follows(line[m.end():], lines[number:number + 5]):
                findings.append("%s:%d: a private key" % (path, number))
        m = BARE_KEY.search(line)
        if m and (len(m.group(0)) >= 100 or key_body_follows("", lines[number:number + 2])):
            findings.append("%s:%d: the body of a private key" % (path, number))
        for what, pattern in TOKENS:
            if pattern.search(line):
                findings.append("%s:%d: %s" % (path, number, what))
        for m in AUTHORIZATION.finditer(line) if not test_source else ():
            # The placeholders of a documentation (your-api-token-here, YOUR_ACCESS_TOKEN) are words without digits.
            if not re.fullmatch(r"[a-z_.-]+|[A-Z_.-]+", m.group("value")):
                findings.append("%s:%d: a credential in a header of authorization" % (path, number))
        for what, pattern in (("a token in a header of the component", HEADER_TOKEN),
                              ("a token of the operator", OPERATOR_TOKEN)):
            for m in pattern.finditer(line):
                if not placeholder(m.group("value")):
                    findings.append("%s:%d: %s" % (path, number, what))
        if armour_in_base64(parts[number - 1]):
            findings.append("%s:%d: a private key in base64" % (path, number))
        if DPAPI_TEXT.search(line):
            findings.append("%s:%d: a blob that DPAPI sealed, in base64 or in hexadecimal" % (path, number))
        for pattern in COMMAND_PASSWORDS:
            for m in pattern.finditer(line):
                value = m.group("value")
                # The sources of the tests write short samples of commands.
                if placeholder(value) or (test_source and (len(value) < 16 or entropy(value) < 3.0)):
                    continue
                findings.append("%s:%d: a password in the options of a command" % (path, number))
        for pattern, what in ((ADDRESS_CREDENTIALS, "credentials in an address"),
                              (OPTION_CREDENTIALS, "credentials in the options of a transfer")):
            for m in pattern.finditer(line):
                if placeholder(m.group("value")) or placeholder(m.group("user")) or \
                        reserved_host(line, m.start(), test_source):
                    continue
                findings.append("%s:%d: %s" % (path, number, what))
        for pattern in patterns:
            for m in pattern.finditer(line):
                value = m.group("value")
                # A public key, its token (publicKeyToken of an assembly) or a count of tokens is no secret.
                lowered = m.group("name").lower()
                if placeholder(value) or "public" in lowered or "per_second" in lowered or "<<" in value:
                    continue
                # A name of words joined by hyphens counts when its last word names the secret (db-password,
                # api-key), not when the secret word only qualifies it (max-tokens, bypass-proxy, token-format).
                if "-" in lowered and not re.search(r"(^|[-_])(password|passwd|passphrase|pwd|pass|mdp|secret|"
                                                    r"token|(api|access|private|auth|application|consumer|secret)"
                                                    r"[-_]?key|(client|application)[-_]?secret)$", lowered):
                    continue
                # A list of strings of C++ names its strings, as words: an initializer counts only for a value
                # of letters and digits without a space, as a password or a key is written.
                if pattern is BRACE_PAIR:
                    if len(value) >= 8 and " " not in value and re.search(r"[0-9]", value) and \
                            re.search(r"[A-Za-z]", value):
                        findings.append("%s:%d: a literal value given to %s" % (path, number, m.group("name")))
                    continue
                # In a configuration every literal of a password counts, and every literal given to a variable
                # named for a password, as in a script or a program outside the tests; elsewhere a literal long
                # and varied enough to be a key or a token.
                full = (configuration and (pattern is not LITERAL or PASSWORD_NAME.search(m.group("name")))) or \
                    ((pattern is QUOTED_ARROW or documentation) and PASSWORD_NAME.search(m.group("name"))) or \
                    (pattern in (LITERAL, QUOTED, SUBSCRIPT, ARROW_FALLBACK, YAML_FLOW) and
                     not test_source and not bundle and PASSWORD_NAME.search(m.group("name")))
                if full or (len(value) >= 16 and entropy(value) >= 3.0):
                    findings.append("%s:%d: a literal value given to %s" % (path, number, m.group("name")))
        if name.lower().endswith(".php"):
            for m in PDO.finditer(line):
                if not placeholder(m.group("value")):
                    findings.append("%s:%d: the password of a PDO" % (path, number))
        if not test_source and (configuration or script or name.lower().endswith(".md")):
            for m in IDENTIFIED.finditer(line):
                if not placeholder(m.group("value")):
                    findings.append("%s:%d: the password of a user of a database" % (path, number))


def staged_files():
    # The paths and the staged content of what the next commit takes, from the top of the repository.
    top = subprocess.run(["git", "rev-parse", "--show-toplevel"], capture_output=True, check=True,
                         text=True).stdout.strip()
    # Every change but a deletion: additions, changes, renames, copies and changes of type (a link become a file).
    out = subprocess.run(["git", "diff", "--cached", "--name-only", "--diff-filter=d", "-z"],
                         capture_output=True, check=True, cwd=top).stdout
    for path in [f for f in out.decode().split("\0") if f]:
        shown = subprocess.run(["git", "show", ":" + path], capture_output=True, cwd=top)
        yield path, shown.stdout if shown.returncode == 0 else OSError(0, "not in the index")


def disk_files(paths):
    for path in paths:
        if os.path.isdir(path):
            continue
        try:
            with open(path, "rb") as f:
                yield path, f.read(64 << 20)
        except OSError as e:
            yield path, e


def main(argv):
    if len(argv) < 2:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    files = staged_files() if argv[1] == "--staged" else disk_files(argv[1:])
    findings = []
    count = 0
    for path, data in files:
        count += 1
        if isinstance(data, OSError):
            findings.append("%s: cannot be read (%s)" % (path, data.strerror))
            continue
        check_content(path, data, findings)
    for f in findings:
        print("SECRET? " + f)
    print("%s: %d file(s) checked, %d finding(s)" % ("REFUSED" if findings else "PASSED", count, len(findings)))
    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
