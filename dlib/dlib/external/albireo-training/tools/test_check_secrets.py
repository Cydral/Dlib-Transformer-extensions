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
import os
import secrets
import shutil
import subprocess
import sys
import tempfile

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
            "deploy.ppk": "PuTTY-User-Key-File-3: ssh-ed25519\nPrivate-Lines: 1\n" + b64(44) + "\n",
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
        }
        utf16 = os.path.join(work, "utf16.txt")
        with open(utf16, "wb") as f:
            f.write(pem.encode("utf-16"))
        with open(os.path.join(work, "utf16le.txt"), "wb") as f:
            f.write(pem.encode("utf-16-le"))
        with open(os.path.join(work, "key.bin"), "wb") as f:
            f.write(b"\x30\x82\x04\xbd\x02\x01\x00\x30\x0d\x06\x09" + secrets.token_bytes(1200))
        for name, content in refused.items():
            path = os.path.join(work, name)
            with open(path, "w") as f:
                f.write(content)
        for name in sorted(list(refused) + ["utf16.txt", "utf16le.txt", "key.bin"]):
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
        }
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
