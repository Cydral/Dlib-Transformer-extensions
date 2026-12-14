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
import math
import os
import re
import subprocess
import sys

KEY_FILES = re.compile(r"\.(pem|key|crt|cer)$", re.IGNORECASE)
FORBIDDEN_NAMES = re.compile(
    r"(^|/)(admin\.token|id_rsa|id_ecdsa|id_ed25519|\.netrc|_netrc|\.pgpass|"
    r"sitemanager\.xml|recentservers\.xml|filezilla\.xml|winscp\.ini)$|"
    r"(^|/)training-relay\.php[^/]*$|"
    r"(^|/|\.)env(\.(?!(example|sample|template|dist)$)[^/.]+)?$|"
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
TOKENS = [
    ("a token of GitHub", re.compile(r"\b(ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{30,}\b|\bgithub_pat_[A-Za-z0-9_]{40,}")),
    ("a key of AWS", re.compile(r"\b(AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("a token of Slack", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("a key of Google", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("a grant of the operator of the relay", re.compile(r"\beyJ2ZXJzaW9uIjox[A-Za-z0-9_-]{40,}\.[A-Za-z0-9_-]{40,}")),
]
# Every character of a password but the delimiters of an address may stand in it (RFC 3986).
ADDRESS_CREDENTIALS = re.compile(r"\b[a-z][a-z0-9+.-]*://(?P<user>[^\s:@/'\"<>\[\]]+):"
                                 r"(?P<value>[^\s@/'\"<>\[\]]+)@", re.IGNORECASE)
OPTION_CREDENTIALS = re.compile(r"\b(curl|wget|lftp)\b[^\n]*?\s(-u|--user)\s+['\"]?(?P<user>[^\s:,'\"]+)[:,]"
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
QUOTED = re.compile(r"""['"](?P<name>[A-Za-z_]*%s[A-Za-z_]*)['"]\s*(=>|:)\s*['"](?P<value>[^'"\n]*)['"]"""
                    % SECRET_NAME, re.IGNORECASE)
# The same pair given by => alone, as an array of PHP writes it: a ternary of C or JavaScript is no pair.
QUOTED_ARROW = re.compile(r"""['"](?P<name>[A-Za-z_]*%s[A-Za-z_]*)['"]\s*=>\s*['"](?P<value>[^'"\n]*)['"]"""
                          % SECRET_NAME, re.IGNORECASE)
# A name given a value at the start of a line: shell, INI and the settings of a service.
SETTING = re.compile(r"""^\s*(export\s+)?(?P<name>[A-Za-z_]*%s[A-Za-z_]*)\s*[=:]\s*"""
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


def check_content(path, data, findings):
    name = path.replace("\\", "/")
    if FORBIDDEN_NAMES.search(name):
        findings.append("%s: a file of keys, credentials or data by its name" % path)
        return
    text = decode(data)
    if text is None:
        if DER_KEY.match(data[:16]):
            findings.append("%s: a private key in DER" % path)
        return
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
    lines = text.splitlines()
    # A line that says "check_secrets: test value" waives itself and the next line, a choice the commit shows.
    waived = set()
    for number, line in enumerate(lines, 1):
        if "check_secrets: test value" in line:
            waived.update((number, number + 1))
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
                # In a configuration every literal of a password counts, and every literal given to a variable
                # named for a password, as in a script or a program outside the tests; elsewhere a literal long
                # and varied enough to be a key or a token.
                full = (configuration and (pattern is not LITERAL or PASSWORD_NAME.search(m.group("name")))) or \
                    ((pattern is QUOTED_ARROW or documentation) and PASSWORD_NAME.search(m.group("name"))) or \
                    (pattern in (LITERAL, QUOTED) and not test_source and not bundle and
                     PASSWORD_NAME.search(m.group("name")))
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
