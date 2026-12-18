# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Checks the tools of the operator against the relay of serve.sh:
    TRAINING_GRANT_TOOL=<albireo-training-grant> python3 test_tools.py <url> <scratch folder of serve.sh>
make_settings.py draws its secrets once, both or neither, writes settings that PHP reads back as
given, mode 600, under their own name and outside any repository, and refuses a private key as
authority; check_hosted.py refuses plain HTTP off the loopback and a token file inside a repository,
passes against the relay once it requires grants, with an installation it registers, a grant issued
for it and the token of the operator, and fails against a relay that creates sessions without grant,
closing the session it was given.
"""
import hashlib
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
SETTINGS_TOOL = os.path.join(HERE, "..", "tools", "make_settings.py")
CHECK_TOOL = os.path.join(HERE, "check_hosted.py")
sys.path.insert(0, HERE)
from check_hosted import infrastructure  # noqa: E402
failures = 0


def check(ok, what):
    global failures
    print("%s %s" % ("ok  " if ok else "FAIL", what))
    if not ok:
        failures += 1


def secret_file(path, value):
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(value + "\n")


def run(command):
    return subprocess.run([sys.executable, "-I"] + command, capture_output=True, text=True)


def settings_command(out, password_file, token_file, authority, *more):
    return [SETTINGS_TOOL, "--out", out, "--db-host", "db.example.test", "--db-name", "relay", "--db-user",
            "relay_user", "--db-password-file", password_file, "--authority", authority, "--operator-token-file",
            token_file] + list(more)


def main():
    url, work = sys.argv[1], sys.argv[2]
    tool = os.environ.get("TRAINING_GRANT_TOOL", "")
    check(bool(tool) and os.path.exists(tool), "TRAINING_GRANT_TOOL names the tool of the grants")
    scratch = tempfile.mkdtemp(prefix="relay-tools-")
    overrides = os.path.join(work, "overrides.json")
    try:
        public = os.path.join(work, "authority.pub")
        private = os.path.join(work, "authority.pem")
        r = run([SETTINGS_TOOL, "--draw-secrets", scratch])
        with open(os.path.join(scratch, "db.pass")) as f:
            password = f.read().strip()
        with open(os.path.join(scratch, "operator.token")) as f:
            token = f.read().strip()
        check(r.returncode == 0 and len(password) == 24 and password.isalnum() and
              any(c.isupper() for c in password) and any(c.islower() for c in password) and
              any(c.isdigit() for c in password) and len(token) == 64 and
              os.stat(os.path.join(scratch, "db.pass")).st_mode & 0o777 == 0o600 and
              os.stat(os.path.join(scratch, "operator.token")).st_mode & 0o777 == 0o600 and
              run([SETTINGS_TOOL, "--draw-secrets", scratch]).returncode != 0,
              "make_settings.py draws the password and the token once, mode 600")

        # A password of quotes and backslashes reaches PHP as written.
        odd = os.path.join(scratch, "odd.pass")
        secret_file(odd, "a'b\\c\\'d e\"f\\")
        out = os.path.join(scratch, "training-relay.php")
        r = run(settings_command(out, odd, os.path.join(scratch, "operator.token"), public,
                                 "--relay-name", "relay.example.test", "--trust-forwarded-proto"))
        php = subprocess.run(["php", "-r", "echo json_encode(require $argv[1]);", out], capture_output=True,
                             text=True)
        settings = json.loads(php.stdout or "{}")
        with open(public) as f:
            key = f.read().strip() + "\n"
        check(r.returncode == 0 and os.stat(out).st_mode & 0o777 == 0o600 and
              settings.get("dsn") == "mysql:host=db.example.test;port=3306;dbname=relay;charset=utf8mb4" and
              settings.get("user") == "relay_user" and settings.get("password") == "a'b\\c\\'d e\"f\\" and
              settings.get("authority_keys") == [key] and settings.get("require_grant") is True and
              settings.get("relay_name") == "relay.example.test" and settings.get("require_https") is True and
              settings.get("trust_forwarded_proto") is True and settings.get("loopback_without_https") is False and
              settings.get("operator_token_hash") == hashlib.sha256(token.encode()).hexdigest() and
              settings.get("storage", "").endswith("/../training-store"),
              "make_settings.py writes settings that PHP reads back as given, mode 600")
        r = run(settings_command(os.path.join(scratch, "settings.php"), odd, os.path.join(scratch, "operator.token"),
                                 public))
        check(r.returncode != 0 and not os.path.exists(os.path.join(scratch, "settings.php")),
              "make_settings.py keeps the name of the settings, which no commit takes")
        # The masters whose infrastructures the relay serves, each named by the fingerprint of its identity.
        fingerprint = secrets.token_hex(32)
        os.makedirs(os.path.join(scratch, "m"))
        bound = os.path.join(scratch, "m", "training-relay.php")
        r = run(settings_command(bound, odd, os.path.join(scratch, "operator.token"), public, "--master", fingerprint))
        php = subprocess.run(["php", "-r", "echo json_encode(require $argv[1]);", bound], capture_output=True,
                             text=True)
        os.makedirs(os.path.join(scratch, "n"))
        wrong = run(settings_command(os.path.join(scratch, "n", "training-relay.php"), odd,
                                     os.path.join(scratch, "operator.token"), public, "--master", "ab" * 16))
        check(r.returncode == 0 and json.loads(php.stdout or "{}").get("masters") == [fingerprint] and
              settings.get("masters") == [] and wrong.returncode != 0 and
              not os.listdir(os.path.join(scratch, "n")),
              "make_settings.py names the masters of the relay by their fingerprints, none by default")

        # A repository of git: a folder .git above the file, whatever git would answer.
        repo = os.path.join(scratch, "repo")
        os.makedirs(os.path.join(repo, ".git"))
        os.makedirs(os.path.join(repo, "deep"))
        r = run(settings_command(os.path.join(repo, "deep", "training-relay.php"), odd,
                                 os.path.join(scratch, "operator.token"), public))
        drawn = run([SETTINGS_TOOL, "--draw-secrets", os.path.join(repo, "deep")])
        check(r.returncode != 0 and drawn.returncode != 0 and not os.listdir(os.path.join(repo, "deep")),
              "make_settings.py writes nothing inside a repository")
        os.makedirs(os.path.join(scratch, "y"))
        r = run(settings_command(os.path.join(scratch, "y", "training-relay.php"), odd,
                                 os.path.join(scratch, "operator.token"), private))
        check(r.returncode != 0 and "is no public key" in r.stderr and not os.listdir(os.path.join(scratch, "y")),
              "make_settings.py refuses a private key as authority")
        # A link to a folder of a repository leads into the repository.
        os.symlink(os.path.join(repo, "deep"), os.path.join(scratch, "link"))
        r = run(settings_command(os.path.join(scratch, "link", "training-relay.php"), odd,
                                 os.path.join(scratch, "operator.token"), public))
        check(r.returncode != 0 and not os.listdir(os.path.join(repo, "deep")),
              "make_settings.py follows the links to a repository")

        # check_hosted.py: plain HTTP on the loopback alone, token files outside the repositories.
        r = run([CHECK_TOOL, "http://relay.example.test/api/training/v1/", "--allow-http", "--new-installation",
                 os.path.join(scratch, "x.token")])
        check(r.returncode != 0 and not os.path.exists(os.path.join(scratch, "x.token")),
              "check_hosted.py refuses plain HTTP off the loopback")
        r = run([CHECK_TOOL, url, "--allow-http", "--new-installation", os.path.join(repo, "deep", "t.token")])
        check(r.returncode != 0 and not os.listdir(os.path.join(repo, "deep")),
              "check_hosted.py keeps the token of test outside the repositories")

        # Against the relay of the tests once it requires grants.
        with open(overrides + ".tmp", "w") as f:
            json.dump({"require_grant": True, "operator_token_hash": hashlib.sha256(token.encode()).hexdigest()}, f)
        os.replace(overrides + ".tmp", overrides)
        tokens = os.path.join(scratch, "check.token")
        r = run([CHECK_TOOL, url, "--allow-http", "--new-installation", tokens])
        lines = [line for line in r.stdout.splitlines() if line.startswith("installation ")]
        installation = lines[0].split()[1].rstrip(",") if lines else ""
        check(r.returncode == 0 and len(installation) == 32 and os.stat(tokens).st_mode & 0o777 == 0o600,
              "check_hosted.py registers an installation")
        command = [CHECK_TOOL, url, "--allow-http", "--token-file", tokens, "--operator-token-file",
                   os.path.join(scratch, "operator.token")]
        # The private key of the operator signs only where its account alone reads it (0.12.0).
        exposed = os.path.join(scratch, "exposed.pem")
        with open(private, "rb") as f:
            exposed_bytes = f.read()
        with open(exposed, "wb") as f:
            f.write(exposed_bytes)
        os.chmod(exposed, 0o644)
        open_key = subprocess.run([tool, "issue", exposed, installation, "127.0.0.1", "--sessions", "1", "--days", "1"],
                                  capture_output=True, text=True)
        os.remove(exposed)
        check(open_key.returncode != 0 and open_key.stdout.strip() == "" and "other accounts" in open_key.stderr,
              "the tool of the grants refuses a private key that other accounts read")
        # A link to a folder of a repository counts as that folder (0.12.0).
        os.symlink(os.path.join(repo, "deep"), os.path.join(scratch, "through"))
        linked = subprocess.run([tool, "keygen", os.path.join(scratch, "through", "k.pem"),
                                 os.path.join(scratch, "through", "k.pub")], capture_output=True, text=True)
        check(linked.returncode != 0 and "repository" in linked.stderr and
              not os.path.exists(os.path.join(repo, "deep", "k.pem")),
              "the tool of the grants follows a link to the folder it leads to before it looks for a repository")
        issued = subprocess.run([tool, "issue", private, installation, "127.0.0.1", "--sessions", "1", "--days", "1",
                                 "--name", "check"], capture_output=True, text=True)
        check(issued.returncode == 0 and issued.stdout.strip() != "", "the tool of the grants issues the grant")
        secret_file(os.path.join(scratch, "check.grant"), issued.stdout.strip())
        r = run(command + ["--grant-file", os.path.join(scratch, "check.grant")])
        check(r.returncode == 0 and "PASSED" in r.stdout and
              "ok   a chunk of 8 MiB and 4 KiB is written" in r.stdout and
              "ok   the relay reports the session of the check closed" in r.stdout,
              "check_hosted.py passes against the relay" + ("" if r.returncode == 0 else ":\n" + r.stdout))
        r = run(command + ["--grant-file", os.path.join(scratch, "check.grant")])
        check(r.returncode == 0, "check_hosted.py passes again with the same grant, its session closed")

        # What the fingerprint of a master derives, as the tool of the grants prints it and as the relay and the
        # check compute it; a relay bound to that master passes the check under its infrastructure alone.
        derived_keys = subprocess.run([tool, "infrastructure", fingerprint], capture_output=True, text=True)
        lookup, join = infrastructure(fingerprint)
        check(derived_keys.returncode == 0 and derived_keys.stdout.split() == ["lookup", lookup, "join", join] and
              subprocess.run([tool, "infrastructure", "ab" * 16], capture_output=True, text=True).returncode != 0,
              "the tool of the grants prints what the fingerprint of a master derives, as the check derives it")
        with open(overrides + ".tmp", "w") as f:
            json.dump({"require_grant": True, "operator_token_hash": hashlib.sha256(token.encode()).hexdigest(),
                       "masters": [fingerprint]}, f)
        os.replace(overrides + ".tmp", overrides)
        r = run(command + ["--grant-file", os.path.join(scratch, "check.grant"), "--master", fingerprint])
        check(r.returncode == 0 and "ok   a session of another infrastructure is refused despite the grant" in r.stdout
              and "ok   a chunk of 8 MiB and 4 KiB is written" in r.stdout,
              "check_hosted.py passes against a relay bound to its master" +
              ("" if r.returncode == 0 else ":\n" + r.stdout))
        r = run(command + ["--grant-file", os.path.join(scratch, "check.grant")])
        check(r.returncode != 0, "without the master, the check fails against a relay bound to it")

        # A relay that creates sessions without grant fails the check, which closes the session it was given.
        with open(overrides + ".tmp", "w") as f:
            json.dump({"require_grant": False, "operator_token_hash": hashlib.sha256(token.encode()).hexdigest()}, f)
        os.replace(overrides + ".tmp", overrides)
        r = run(command)
        check(r.returncode != 0 and "FAIL a session needs a grant of the operator" in r.stdout and
              "ok   the relay reports the session created without grant closed" in r.stdout,
              "check_hosted.py fails without grants required and closes the session it was given")
    finally:
        if os.path.exists(overrides):
            os.remove(overrides)
        shutil.rmtree(scratch, ignore_errors=True)
    print("%s: %d failure(s)" % ("FAILED" if failures else "PASSED", failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
