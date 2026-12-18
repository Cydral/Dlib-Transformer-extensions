# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Checks check_secrets.py on secrets planted in a scratch folder, drawn at random at each run so that
this file holds none:
    python3 test_check_secrets.py
Each planted file must be refused, each harmless one must pass, and --staged must read what a
scratch repository of git stages: a key staged then cleaned from the working copy, a link turned
into a file of a key.
"""
import base64
import gzip
import io
import json
import lzma
import os
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(HERE, "check_secrets.py")
failures = 0


def check(ok, what):
    global failures
    print("%s %s" % ("ok  " if ok else "FAIL", what))
    if not ok:
        failures += 1


def b64(n):
    # n characters of base64, as the body of a key holds.
    return base64.b64encode(secrets.token_bytes(n)).decode()[:n]


def word(n=20):
    return secrets.token_urlsafe(n)


def mixed(n=24):
    # A password as the tools of the relay draw it: letters of both cases and digits.
    alphabet = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    return "aZ7" + "".join(secrets.choice(alphabet) for _ in range(n - 3))


def armour(kind, end=False):
    # The first or last line of a key, put together here so that this file holds none.
    return "-----" + ("END " if end else "BEGIN ") + kind + " KEY-----"


def run(args, cwd=None):
    r = subprocess.run([sys.executable, "-I", TOOL] + args, capture_output=True, text=True, cwd=cwd)
    return r.returncode, r.stdout


def main():
    work = tempfile.mkdtemp(prefix="check-secrets-")
    try:
        ec = "EC " + "PRIVATE"
        pem = armour(ec) + "\n" + b64(64) + "\n" + b64(48) + "\n" + armour(ec, True) + "\n"
        refused = {
            "key.txt": pem,
            "embed.cpp": 'const char* signing =\n    "' + armour(ec) + '\\n"\n    "' + b64(64) + '\\n"\n',
            "op.json": '{"authority": "' + armour(ec) + "\\r\\n" + b64(64) + "\\r\\n" + b64(40) + '"}\n',
            "settings.php": "<?php return ['authority_key' => \"" + armour(ec) + "\\n" + b64(64) + "\\n\"];\n",
            "encrypted.txt": armour("RSA " + "PRIVATE") + "\nProc-Type: 4,ENCRYPTED\nDEK-Info: AES-128-CBC,"
                             + secrets.token_hex(16).upper() + "\n\n" + b64(64) + "\n",
            "bare.cpp": 'static const char* operator_signing = "' + "MHcCAQEE" + b64(150) + '";\n',
            "bare_lines.cpp": 'const char* k =\n    "' + "MIGHAgEAMBMG" + b64(52) + '"\n    "' + b64(64) + '";\n',
            "deploy.ppk": "PuTTY-User-" + "Key-File-3: ssh-ed25519\nPrivate-Lines: 1\n" + b64(44) + "\n",
            "sitemanager.xml": "<FileZilla3><Servers><Server><Pass encoding=\"base64\">" + b64(24) +
                               "</Pass></Server></Servers></FileZilla3>\n",
            ".netrc": "machine ftp.cluster.hosting.example login operator password " + word() + "\n",
            "my.cnf": "[client]\nuser=training\npassword=" + word() + "\n",
            "hosting.php": "<?php return ['user' => 'training', 'pass' => '" + word() + "'];\n",
            "deploy.sh": "mysqldump " + "mysql" + "://training:" + "Pa(ss),w0rd;" + word(8) + "@db.cluster.ovh" + ".net/t\n",
            "transfer.sh": "SFTP_PASS='" + word() + "'\n",
            "mirror.sh": "lftp " + "-u operator," + word() + " sftp" + "://ftp.cluster.ovh" + ".net\n",
            "notes.txt": "grant " + "eyJ2ZXJzaW9uIjox" + word(48) + "." + word(48) + "\n",
            "ci.yml": "env:\n  TOKEN: " + "ghp" + "_" + secrets.token_hex(18) + "\n",
            "app.config": '<add name="relay" connectionString="Server=db;User Id=training;Password=' + word() + ';" />\n',
            "settings.xml": "<settings><Password>" + word() + "</Password></settings>\n",
            "training-relay.php.bak": "<?php return ['user' => 'training'];\n",
            "db.pass": word(18) + "\n",
            "relay-settings.txt": "return [\n    'dsn' => 'mysql:host=db;dbname=relay',\n    'password' => '" +
                                  word(18) + "',\n];\n",
            ".env.local": "LOG_LEVEL=debug\n",
            "deploy.ps1": '$password = "' + word(9) + '"\n',
            "winscp.ps1": '$session = New-Object WinSCP.SessionOptions -Property @{\n    Password = "' + word(8) + '"\n}\n',
            "secure.ps1": "$s = ConvertTo-SecureString " + '"' + word(9) + '"' + " -AsPlainText -Force\n",
            "backup.sh": "mysqldump " + "-u training " + "-p" + word(9) + " training > dump.sql\n",
            "copy.sh": "sshpass " + "-p '" + word(9) + "' sftp operator@ftp.cluster.ovh" + ".net\n",
            "wp.php": "<?php define('DB_" + "PASSWORD', '" + word(9) + "');\n",
            "db.php": "<?php $db" + "pass = '" + word(9) + "';\n",
            "pdo.php": "<?php $db = new PDO($dsn, 'training', '" + word(9) + "');\n",
            "rsa.txt": "MIIEvA" + "IBADANBgkqhkiG9w0BAQEFAASC" + b64(120) + "\n",
            "openssh.txt": "b3BlbnNzaC1" + "rZXktdjE" + b64(120) + "\n",
            # The documentation is read as any other file, and SQL, Apache, CMake and short literals of a program.
            "settings.md": "```php\nreturn ['user' => 'training', 'password' => '" + word(6) + "'];\n```\n",
            "transfer.md": "lftp " + "sftp" + "://operator:" + word(9) + "@backup/www\n",
            "users.sql": "CREATE USER 'relay'@'localhost' IDENTIFIED " + "BY '" + word(9) + "';\n",
            ".htaccess": "SetEnv DB_" + "PASSWORD " + word(9) + "\n",
            "relay.cmake": "set(RELAY_" + "PASSWORD \"" + word(9) + "\")\n",
            "connect.py": "db_" + "password = \"" + word(6) + "\"\n",
            "connect.cpp": "const std::string relay_" + "password = \"" + word(6) + "\";\n",
            "config.md": "```json\n{\"pass" + "word\": \"" + word(6) + "\"}\n```\n",
            "deploy.md": "```bash\nexport DB_" + "PASSWORD=" + word(6) + "\n```\n",
            "server.md": "```\nServer=db;Pass" + "word=" + word(6) + ";\n```\n",
            "apache.md": "```apache\nSetEnv RELAY_" + "PASSWORD " + word(6) + "\n```\n",
            "settings.py": "SETTINGS = {\"pass" + "word\": \"" + word(6) + "\"}\n",
            # The tokens of the component in their headers, a token named for its operator, a value alone in a
            # file, subscripts, initializers, fallbacks and mappings on one line, names of environments, keys of
            # PuTTY, in base64 and in JWK, and credentials attached to their option (0.12.0).
            "headers.py": "HEADERS = {\"X-Training-" + "Operator\": \"" + secrets.token_hex(32) + "\"}\n",
            "probe.sh": "curl -H \"X-Training-" + "Token: " + secrets.token_hex(32) + "\" https" + "://relay.cluster.ovh" +
                        ".net/api/training/v1/sessions\n",
            "admin.ps1": "@{ \"X-Albireo-" + "Admin\" = \"" + secrets.token_hex(32) + "\" }\n",
            "operator.json": "{\"operator\": \"" + secrets.token_hex(32) + "\"}\n",
            "operator-token.txt": secrets.token_hex(32) + "\n",
            "db-password.txt": mixed() + "\n",
            "subscript.py": "settings[\"pass" + "word\"] = \"" + word(9) + "\"\n",
            "fallback.php": "<?php return ['pass" + "word' => getenv('DB') ?: '" + word(9) + "'];\n",
            "init.cpp": "const std::map<std::string, std::string> m = {{\"pass" + "word\", \"" + mixed(12) + "\"}};\n",
            "flow.yml": "db: {pass" + "word: " + word(9) + "}\n",
            ".env.production.local": "DB_" + "PASSWORD=" + word(9) + "\n",
            "putty.txt": "PuTTY-User-" + "Key-File-3: ssh-ed25519\nPrivate-Lines: 1\n" + b64(44) + "\n",
            "pem64.txt": base64.b64encode(pem.encode()).decode() + "\n",
            "key.jwk": "{\"kty\": \"EC\", \"crv\": \"P-256\", \"d\": \"" +
                       base64.urlsafe_b64encode(secrets.token_bytes(32)).decode().rstrip("=") + "\"}\n",
            "attached.sh": "curl " + "-uoperator:" + word(9) + " sftp" + "://ftp.cluster.ovh" + ".net/www\n",
            "notebook.ipynb": json.dumps({"cells": [{"cell_type": "code", "source": ["db_" + "password = \"" + word(6) +
                                                                                    "\"\n"]}]}) + "\n",
            "dpapi.txt": base64.b64encode(bytes.fromhex("01000000d08c9ddf" + "0115d1118c7a00c04fc297eb") +
                                          secrets.token_bytes(60)).decode() + "\n",
            # Since the second review of 0.12.0: the tokens of other services, a header of authorization, DPAPI
            # in hexadecimal and after the mark of a browser, a key of JWK of type oct written as an object of a
            # script, and a key in base64 after a certificate.
            "hf.txt": "token = hf" + "_" + mixed(34) + "\n",
            "llm-key.txt": "key: sk" + "-proj-" + mixed(40) + "\n",
            "llm-key-2.txt": "sk" + "-ant-api03-" + mixed(40) + "\n",
            "stripe.txt": "sk" + "_live_" + mixed(30) + "\n",
            "azure.txt": "DefaultEndpointsProtocol=https;Account" + "Key=" + b64(88) + ";\n",
            "bearer.sh": "curl -H \"Author" + "ization: Bearer " + word(32) + "\" https://api.example.org/\n",
            "secure.txt": "01000000" + "d08c9ddf0115d1118c7a00c04fc297eb" + secrets.token_hex(60) + "\n",
            "local_state.json": "{\"os_crypt\": {\"encrypted_key\": \"" + base64.b64encode(
                b"DPAPI" + bytes.fromhex("01000000d08c9ddf" + "0115d1118c7a00c04fc297eb") +
                secrets.token_bytes(60)).decode() + "\"}}\n",
            "jwk.js": "const key = {kty: 'oct', k: '" + base64.urlsafe_b64encode(secrets.token_bytes(32)).decode()
                      .rstrip("=") + "'};\n",
            "bundle64.txt": base64.b64encode(("Bag Attributes\n    localKeyID: 01\n" + pem).encode()).decode() + "\n",
            # A key in base64 over lines of 76 characters, and in quoted lines of a script; a store of PKCS#12 in
            # base64 in a configuration; a name ended by secret-key; files named env; a digest-like token in files
            # whose names hold no word of a digest.
            "pem76.txt": base64.encodebytes(pem.encode()).decode(),
            "pem_lines.py": "KEY = (\n" + "".join("    \"%s\"\n" % l for l in
                                                   base64.encodebytes(pem.encode()).decode().splitlines()) + ")\n",
            "store.yml": "store: " + base64.b64encode(b"\x30\x82\x04\x00\x02\x01\x03\x30\x82\x03\xc6" +
                                                     secrets.token_bytes(300)).decode() + "\n",
            "minio.json": "{\"minio-secret-key\": \"" + mixed(24) + "\"}\n",
            "env": "DB_" + "PASSWORD=" + word(9) + "\n",
            "env.production": "DB_" + "PASSWORD=" + word(9) + "\n",
            "shared_secret.txt": secrets.token_hex(32) + "\n",
            "summary.txt": secrets.token_hex(32) + "\n",
            # Base64 with escaped line ends in one line of JSON, opened after a name in YAML, joined by operators.
            "key.json": json.dumps({"key": base64.encodebytes(pem.encode()).decode()}) + "\n",
            "tls.yml": "tls_key: " + "\n  ".join(base64.encodebytes(pem.encode()).decode().splitlines()) + "\n",
            "key.php": "<?php $k = " + " .\n    ".join('"%s"' % l for l in
                                                     base64.encodebytes(pem.encode()).decode().splitlines()) + ";\n",
            "after_words.txt": "Key for production environment\nand words below\n" +
                               base64.encodebytes(pem.encode()).decode(),
        }
        utf16 = os.path.join(work, "utf16.txt")
        with open(utf16, "wb") as f:
            f.write(pem.encode("utf-16"))
        with open(os.path.join(work, "utf16le.txt"), "wb") as f:
            f.write(pem.encode("utf-16-le"))
        with open(os.path.join(work, "key.bin"), "wb") as f:
            f.write(b"\x30\x82\x04\xbd\x02\x01\x00\x30\x0d\x06\x09" + secrets.token_bytes(1200))
        binaries = {
            "bundle.bin": b"\x30\x82\x04\x00\x02\x01\x03\x30\x82\x03\xc6" + secrets.token_bytes(900),
            "encrypted.der": b"\x30\x82\x02\x10\x30\x5c\x06\x09\x2a\x86\x48\x86\xf7\x0d\x01\x05\x0d" +
                             secrets.token_bytes(500),
            "blob.bin": bytes.fromhex("01000000d08c9ddf" + "0115d1118c7a00c04fc297eb") + secrets.token_bytes(200),
            "indefinite.p12.bin": b"\x30\x80\x02\x01\x03\x30\x80" + secrets.token_bytes(900),
            "pbes1.der": b"\x30\x82\x02\x10\x30\x1a\x06\x09\x2a\x86\x48\x86\xf7\x0d\x01\x05\x03" +
                         secrets.token_bytes(500),
            "pkcs12pbe.der": b"\x30\x82\x02\x10\x30\x1c\x06\x0a\x2a\x86\x48\x86\xf7\x0d\x01\x0c\x01\x03" +
                             secrets.token_bytes(500),
        }
        for name, content in binaries.items():
            with open(os.path.join(work, name), "wb") as f:
                f.write(content)
        with zipfile.ZipFile(os.path.join(work, "keys.zip"), "w") as z:
            z.writestr("deploy/key.pem", pem)
        # A key in a ZIP after a prefix, as a self-extracting program carries it, in a tar compressed by gzip, and
        # in a file compressed by xz; an archive of 7-Zip, which the check cannot read.
        prefixed = io.BytesIO()
        with zipfile.ZipFile(prefixed, "w") as z:
            z.writestr("key.pem", pem)
        with open(os.path.join(work, "setup.exe"), "wb") as f:
            f.write(b"MZ" + secrets.token_bytes(4000) + prefixed.getvalue())
        with tarfile.open(os.path.join(work, "keys.tar.gz"), "w:gz") as archive:
            member = tarfile.TarInfo("deploy/key.pem")
            member.size = len(pem.encode())
            archive.addfile(member, io.BytesIO(pem.encode()))
        with open(os.path.join(work, "key.pem.xz"), "wb") as f:
            f.write(lzma.compress(pem.encode()))
        with open(os.path.join(work, "keys.7z"), "wb") as f:
            f.write(b"7z\xbc\xaf\x27\x1c" + secrets.token_bytes(200))
        # Compressed files read under the name of what they hold, every stream of them, archives after a prefix
        # of text, LZMA alone, and the formats the check cannot read.
        with open(os.path.join(work, "prod.env.gz"), "wb") as f:
            f.write(gzip.compress(b"DB_HOST=db\nDB_" + b"PASSWORD=" + word(9).encode() + b"\n"))
        with open(os.path.join(work, "settings.ini.gz"), "wb") as f:
            f.write(gzip.compress(b"[db]\npass" + b"word = " + word(9).encode() + b"\n"))
        with tarfile.open(os.path.join(work, "home.tar.gz"), "w:gz") as archive:
            member = tarfile.TarInfo(".netrc")
            member.size = 9
            archive.addfile(member, io.BytesIO(b"machine x"))
        with open(os.path.join(work, "two.gz"), "wb") as f:
            f.write(gzip.compress(b"nothing\n") + gzip.compress(pem.encode()))
        with open(os.path.join(work, "key.lzma"), "wb") as f:
            f.write(lzma.compress(pem.encode(), format=lzma.FORMAT_ALONE))
        with open(os.path.join(work, "data.Z"), "wb") as f:
            f.write(b"\x1f\x9d" + secrets.token_bytes(200))
        carried = io.BytesIO()
        with tarfile.open(fileobj=carried, mode="w:gz") as archive:
            member = tarfile.TarInfo("key.pem")
            member.size = len(pem.encode())
            archive.addfile(member, io.BytesIO(pem.encode()))
        with open(os.path.join(work, "installer.sh"), "wb") as f:
            f.write(b"#!/bin/sh\n" + b"# an installer that carries its files\n" * 400 + b"exit 0\n" + carried.getvalue())
        # A script that carries a tar compressed by xz, a package of Debian (ar), a member of a ZIP compressed by
        # bzip2, which the check does not decompress.
        carried_xz = io.BytesIO()
        with tarfile.open(fileobj=carried_xz, mode="w:xz") as archive:
            member = tarfile.TarInfo("key.pem")
            member.size = len(pem.encode())
            archive.addfile(member, io.BytesIO(pem.encode()))
        with open(os.path.join(work, "installer_xz.sh"), "wb") as f:
            f.write(b"#!/bin/sh\n" + b"# an installer that carries its files\n" * 400 + b"exit 0\n" +
                    carried_xz.getvalue())
        with open(os.path.join(work, "package.deb"), "wb") as f:
            f.write(b"!<arch>\ndebian-binary   " + b"0" * 36 + b"\n2.0\n" + gzip.compress(b"nothing"))
        with zipfile.ZipFile(os.path.join(work, "bzip2.zip"), "w", zipfile.ZIP_BZIP2) as z:
            z.writestr("notes.txt", "nothing\n")
        # An archive whose member is corrupted, and one nested deeper than the check reads: neither is known to be
        # free of secrets.
        with zipfile.ZipFile(os.path.join(work, "corrupt.zip"), "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("notes.txt", "nothing " * 400)
        with open(os.path.join(work, "corrupt.zip"), "r+b") as f:
            data = bytearray(f.read())
            at = data.find(b"notes.txt") + len(b"notes.txt")
            for k in range(at, at + 40):
                data[k] ^= 0x5a
            f.seek(0)
            f.write(bytes(data))
        inner, middle = io.BytesIO(), io.BytesIO()
        with zipfile.ZipFile(inner, "w") as z:
            z.writestr("readme.txt", "nothing\n")
        with zipfile.ZipFile(middle, "w") as z:
            z.writestr("inner.zip", inner.getvalue())
        with zipfile.ZipFile(os.path.join(work, "nested.zip"), "w") as z:
            z.writestr("middle.zip", middle.getvalue())
        for name, content in refused.items():
            path = os.path.join(work, name)
            with open(path, "w") as f:
                f.write(content)
        for name in sorted(list(refused) + ["utf16.txt", "utf16le.txt", "key.bin", "keys.zip", "corrupt.zip",
                                            "nested.zip", "setup.exe", "keys.tar.gz", "key.pem.xz", "keys.7z",
                                            "prod.env.gz", "settings.ini.gz", "home.tar.gz", "two.gz", "key.lzma",
                                            "data.Z", "installer.sh", "installer_xz.sh", "package.deb",
                                            "bzip2.zip"] +
                           list(binaries)):
            code, out = run([os.path.join(work, name)])
            check(code == 1 and "SECRET?" in out, "refused: %s" % name)

        harmless = {
            "operator.pub.pem": armour("PUBLIC") + "\n" + b64(64) + "\n" + b64(24) + "\n" + armour("PUBLIC", True) + "\n",
            "sample.php": "<?php return ['password' => 'change me', 'pass' => '', 'port' => '3306'];\n",
            "constants.cpp": 'const char* first_line = "' + armour(ec) + '";\n',
            "waived.cpp": "// check_secrets: test value\nconst char* token = \"" + word(24) + "\";\n",
            "short_line.cpp": 'const string key_line = "' + "MIIEvQIBADANBgkqhkiG9w0BAQEFAASC" + b64(32) + '";\n'
                              'DLIB_TEST(values(key_open + key_line) == list({ key_line }));\n',
            "proxy.cpp": "// [http://][user[:password]@]host[:port][/]\n",
            "README.md": "The relay answers on https://user:secret@relay.example/ in the samples.\n",
            ".env.example": "DB_PASSWORD=change me\n",
            "options.ini": "bypass = true\nretries = 3\n",
            "deploy_prompt.sh": "mysqldump " + "-u training -p training > dump.sql\n",
            "CMakeLists.txt": "set(TOKEN_COUNT 4)\nset(PASSWORD_HINT \"change me\")\n",
            "schema.sql": "CREATE TABLE tokens (token CHAR(64) NOT NULL, secret_hash CHAR(64));\n",
            "guide.md": "Run `" + "mysql -u training -p` and type the password it asks for.\n",
            "sample.md": "```json\n{\"password\": \"change me\", \"port\": 3306}\n```\n",
            "form.min.js": "var f={\"password\":\"text\",\"email\":\"email\"};\n",
            "pins.sha256": secrets.token_hex(32) + "\n",
            "commit.txt": secrets.token_hex(20) + "\n",
            "VERSION": "0.12.0\n",
            "names.cpp": "for (const char* k : { \"max_tokens\", \"max_completion_tokens\" })\n",
            "strings.cpp": "{ \"relay_password\", { \"Password\", \"Mot de passe\", \"Passwort\" } },\n",
            "header.py": "HEADERS = {\"X-Training-" + "Token\": token}\n",
            # Names whose secret word only qualifies them, files named for env without being one, a digest named
            # for it, an identifier of words, and a header of authorization given by a variable.
            "client.json": "{\"bypass-proxy\": \"localhost\", \"max-tokens\": \"auto\", \"token-format\": \"json\"}\n",
            "env.d.ts": "declare const API_URL: string;\n",
            "env.example.sh": "export DB_PASSWORD=change me\n",
            "checksum.txt": secrets.token_hex(32) + "\n",
            "RELEASE": "AlbireoTraining2026Release\n",
            "auth.py": "headers = {\"Authorization\": \"Bearer \" + token}\n",
            "api.md": "Send `Authorization: Bearer your-api-token-here` with each request.\n",
            "api2.md": "Or `Authorization: Bearer YOUR_ACCESS_TOKEN` in the samples.\n",
            "env.c": "#include <stdlib.h>\nconst char* home(void) { return getenv(\"HOME\"); }\n",
            "Env.java": "final class Env { static String home() { return System.getenv(\"HOME\"); } }\n",
            "installer.sha": secrets.token_hex(32) + "\n",
        }
        # Archives and compressed files that hold nothing secret.
        with tarfile.open(os.path.join(work, "docs.tar.gz"), "w:gz") as archive:
            member = tarfile.TarInfo("docs/readme.txt")
            member.size = 8
            archive.addfile(member, io.BytesIO(b"nothing\n"))
        with open(os.path.join(work, "notes.txt.gz"), "wb") as f:
            f.write(gzip.compress(b"nothing secret here\n"))
        for name in ("docs.tar.gz", "notes.txt.gz"):
            code, out = run([os.path.join(work, name)])
            check(code == 0, "passed: %s" % name)
        with open(os.path.join(work, "certificate.der"), "wb") as f:
            f.write(b"\x30\x82\x03\x00\x30\x82\x02\xe8" + secrets.token_bytes(700))
        code, out = run([os.path.join(work, "certificate.der")])
        check(code == 0, "passed: a certificate in DER")
        for name, content in harmless.items():
            path = os.path.join(work, name)
            with open(path, "w") as f:
                f.write(content)
            code, out = run([path])
            check(code == 0, "passed: %s" % name)

        # --staged reads the index: a key staged then cleaned from the working copy, a link become a key.
        repo = os.path.join(work, "repo")
        os.makedirs(repo)
        git = ["git", "-c", "user.name=test", "-c", "user.email=test@example.org"]
        subprocess.run(git + ["init", "-q"], cwd=repo, check=True)
        with open(os.path.join(repo, "notes.txt"), "w") as f:
            f.write("nothing\n")
        os.symlink("notes.txt", os.path.join(repo, "link"))
        subprocess.run(git + ["add", "-A"], cwd=repo, check=True)
        subprocess.run(git + ["commit", "-q", "-m", "first"], cwd=repo, check=True)
        with open(os.path.join(repo, "notes.txt"), "w") as f:
            f.write(pem)
        subprocess.run(git + ["add", "notes.txt"], cwd=repo, check=True)
        with open(os.path.join(repo, "notes.txt"), "w") as f:
            f.write("nothing\n")
        code, out = run(["--staged"], cwd=repo)
        check(code == 1 and "notes.txt" in out, "--staged reads the staged content, not the working copy")
        subprocess.run(git + ["reset", "-q"], cwd=repo, check=True)
        os.remove(os.path.join(repo, "link"))
        with open(os.path.join(repo, "link"), "w") as f:
            f.write(pem)
        subprocess.run(git + ["add", "link"], cwd=repo, check=True)
        sub = os.path.join(repo, "sub")
        os.makedirs(sub)
        code, out = run(["--staged"], cwd=sub)
        check(code == 1 and "link" in out, "--staged reads a link become a file, from a subfolder too")
        subprocess.run(git + ["reset", "-q", "--hard"], cwd=repo, check=True)
        code, out = run(["--staged"], cwd=repo)
        check(code == 0, "--staged passes when nothing is staged")
    finally:
        shutil.rmtree(work, ignore_errors=True)
    print("%s: %d failure(s)" % ("FAILED" if failures else "PASSED", failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
