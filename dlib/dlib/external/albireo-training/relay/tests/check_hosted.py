# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Checks the relay once the website publishes it, leaving only rows that the relay forgets by itself:

    python3 check_hosted.py <url> --new-installation <token file>
        registers an installation under a token drawn here, kept in <token file> (mode 600, outside
        any repository of git), and prints its identifier, for which the operator issues a grant of
        test (albireo-training-grant issue ... --sessions 1 --days 1);
    python3 check_hosted.py <url> --token-file <token file> [--grant-file <grant file>]
                            [--operator-token-file <file>] [--master <fingerprint>]
        checks the transport, the headers, the routes the relay names, the directory of a revision
        held (304), the refusals and the files the relay never serves; with the grant, a session
        under a lookup drawn here (listed to nobody else) created, a chunk of the largest size
        written in it, read back and dropped, a poll and a removal of keys of its owner, and the
        session closed whatever happens in between, which the relay then reports closed; with the
        token of the operator, its counts. A relay whose setting masters names the infrastructures it
        serves takes the session under the infrastructure of the master named by --master alone,
        where the students of that master pass it over, its description being signed by no master,
        and refuses one under a lookup drawn here.

<url> is the address of the relay, https://cydral-technology.eu/api/training/v1/. --allow-http
serves the tests of the component against the relay of serve.sh, on the loopback alone: the server
of PHP of the tests reads no .htaccess, and the files the relay never serves are checked on another
host only. Each failure names the status and the error the relay gave.
"""
import argparse
import base64
import hashlib
import hmac
import http.client
import json
import os
import re
import secrets
import sys
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
RELAY = os.path.join(HERE, "..", "api", "training", "v1")
LOOPBACK = ("127.0.0.1", "::1", "localhost")
failures = 0


def check(ok, what):
    global failures
    print("%s %s" % ("ok  " if ok else "FAIL", what))
    if not ok:
        failures += 1


class no_redirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


opener = urllib.request.build_opener(no_redirect)
# The files the relay never serves are asked for without a token, their redirections followed to the end.
follower = urllib.request.build_opener()


class answer:
    def __init__(self, status, headers, raw):
        self.status = status
        self.headers = headers if headers is not None else http.client.HTTPMessage()
        self.raw = raw
        try:
            j = json.loads(raw or b"{}")
        except ValueError:
            j = None
        self.json = j if isinstance(j, dict) else {}

    def error(self):
        return self.json.get("error", "")

    def __str__(self):
        # What a failure shows: the status and the error of the relay, never a body that may hold a secret.
        if self.status == 0:
            return "no answer: %s" % self.raw.decode(errors="replace")[:200]
        # A refusal without the answer of the relay comes from the server or its application firewall, which
        # refuses PUT, DELETE and PATCH on a shared hosting of OVHcloud while it is active.
        before = ", not an answer of the relay (server or firewall)" if self.status >= 400 and not self.error() else ""
        return "status %d%s%s" % (self.status, ", error " + self.error() if self.error() else "", before)


def call(url, method="GET", token=None, body=None, extra=None, attempts=3, follow=False):
    headers = {"User-Agent": "albireo-training-check"}
    if token:
        headers["X-Training-Token"] = token
    data = None
    if isinstance(body, bytes):
        data = body
        headers["Content-Type"] = "application/octet-stream"
    elif body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    headers.update(extra or {})
    for attempt in range(attempts):
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with (follower if follow else opener).open(req, timeout=180) as r:
                a = answer(r.status, r.headers, r.read())
        except urllib.error.HTTPError as e:
            a = answer(e.code, e.headers, e.read() or b"")
        except (OSError, http.client.HTTPException) as e:
            # A reset, a timeout or a refusal of the connection: what a front or a firewall gives.
            return answer(0, None, str(e).encode())
        # A rate or a busy database gives a pause, which is waited for once or twice.
        wait = a.headers.get("Retry-After", "")
        if a.status in (429, 503) and a.error() not in ("configuration", "schema") and wait.isdigit() and \
                int(wait) <= 120 and attempt + 1 < attempts:
            time.sleep(int(wait) + 1)
            continue
        return a
    return a


def derived(token):
    return hashlib.sha256(("installation|" + hashlib.sha256(token.encode()).hexdigest()).encode()).hexdigest()[:32]


def inside_repository(path):
    folder = os.path.dirname(os.path.realpath(path))
    while True:
        if os.path.lexists(os.path.join(folder, ".git")):
            return True
        parent = os.path.dirname(folder)
        if parent == folder:
            return False
        folder = parent


def read_first_line(path, what):
    try:
        with open(path, "r", encoding="ascii") as f:
            value = f.readline().strip()
    except (OSError, UnicodeDecodeError) as e:
        raise SystemExit("%s: %s cannot be read (%s)" % (what, path, e))
    if not value:
        raise SystemExit("%s: %s is empty" % (what, path))
    return value


def expected_schema():
    try:
        with open(os.path.join(RELAY, "relay.php"), "r", encoding="utf-8") as f:
            m = re.search(r"schema_version\(\) !== '(\d+)'", f.read())
        return m.group(1) if m else ""
    except OSError:
        return ""


def local_file(name):
    try:
        with open(os.path.join(RELAY, name), "rb") as f:
            return f.read()
    except OSError:
        return None


def infrastructure(fingerprint):
    # What the fingerprint of the identity of a master derives, as derive_infrastructure_keys() of core/keys.h
    # does it: HKDF-SHA-256 of the fingerprint in hexadecimal, under a salt and a label of each value.
    def hkdf(info, n):
        prk = hmac.new(b"albireo-training infrastructure", fingerprint.encode(), hashlib.sha256).digest()
        out, block, counter = b"", b"", 1
        while len(out) < n:
            block = hmac.new(prk, block + info + bytes([counter]), hashlib.sha256).digest()
            out += block
            counter += 1
        return out[:n]
    return hkdf(b"lookup", 16).hex(), hashlib.sha256(hkdf(b"join", 32)).hexdigest()


def main(argv):
    p = argparse.ArgumentParser(description="Checks the relay of Albireo-Training on the hosting.")
    p.add_argument("url")
    p.add_argument("--new-installation")
    p.add_argument("--token-file")
    p.add_argument("--grant-file")
    p.add_argument("--operator-token-file")
    p.add_argument("--allow-http", action="store_true")
    p.add_argument("--master")
    a = p.parse_args(argv[1:])
    if a.master is not None and not re.fullmatch(r"[0-9a-f]{64}", a.master):
        raise SystemExit("--master: the fingerprint of the identity of a master holds 64 hexadecimal digits")
    base = a.url if a.url.endswith("/") else a.url + "/"
    parts = urllib.parse.urlsplit(base)
    loopback = parts.hostname in LOOPBACK
    if parts.scheme != "https" and not (a.allow_http and parts.scheme == "http" and loopback):
        raise SystemExit("the relay is reached over HTTPS, in HTTP on the loopback alone (--allow-http)")
    api = base + "index.php/"

    if a.new_installation:
        if inside_repository(a.new_installation):
            raise SystemExit("--new-installation: the token stays outside every repository of git")
        # The file is made first, so that a token the relay registered is never lost.
        try:
            fd = os.open(a.new_installation, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except OSError as e:
            raise SystemExit("--new-installation: %s" % e)
        token = secrets.token_hex(32)
        with os.fdopen(fd, "w") as f:
            f.write(token + "\n")
        r = call(api + "installations", "POST", token)
        installation = r.json.get("installation", "")
        check(r.status == 200 and installation == derived(token), "an installation is registered (%s)" % r)
        if r.status == 200:
            print("installation %s, its token in %s" % (installation, a.new_installation))
        else:
            os.remove(a.new_installation)
        return 1 if failures else 0

    if not a.token_file:
        raise SystemExit("--new-installation or --token-file is expected")
    token = read_first_line(a.token_file, "--token-file")
    grant = read_first_line(a.grant_file, "--grant-file") if a.grant_file else ""
    operator = read_first_line(a.operator_token_file, "--operator-token-file") if a.operator_token_file else ""

    # The request in plain HTTP carries no token: what crosses the network in clear holds no secret.
    if parts.scheme == "https":
        r = call("http://" + parts.netloc + parts.path + "index.php/sessions")
        target = urllib.parse.urlsplit(r.headers.get("Location", ""))
        redirected = r.status in (301, 302, 307, 308) and target.scheme == "https" and \
            target.hostname == parts.hostname and target.path.startswith(parts.path)
        check(redirected or (r.status == 403 and r.error() == "https"),
              "plain HTTP is redirected to the same address in HTTPS or refused (%s)" % r)

    r = call(api + "installations", "POST", token)
    check(r.status == 200 and r.json.get("installation") == derived(token),
          "the installation of the token keeps the identifier its token gives (%s)" % r)
    r = call(api + "sessions", token=token)
    check(r.status == 200 and isinstance(r.json.get("sessions"), list), "the directory answers (%s)" % r)
    check(r.headers.get("X-Training-Relay", "") == "poll, bans",
          "the relay names the routes of version 0.10.0 (%s)" % r.headers.get("X-Training-Relay", "none"))
    # The directory of a revision held comes back as 304 through the server of the hosting (0.10.0).
    listed = api + "sessions?lookup=" + secrets.token_hex(16)
    r = call(listed, token=token)
    tag = r.headers.get("ETag", "")
    held = call(listed, token=token, extra={"If-None-Match": tag}) if tag else r
    check(r.status == 200 and len(tag) == 34 and held.status == 304,
          "the directory of a revision held comes back as 304 (%s, then %s)" % (r, held))
    policies = r.headers.get_all("Content-Security-Policy") or []
    check(any("default-src 'none'" in v and "sandbox" in v for v in policies) and
          set(r.headers.get_all("X-Frame-Options") or []) == {"DENY"} and
          set(r.headers.get_all("X-Content-Type-Options") or []) == {"nosniff"} and
          "no-store" in ",".join(r.headers.get_all("Cache-Control") or []),
          "no answer can run, load, be framed or be kept")
    if parts.scheme == "https":
        check("max-age" in r.headers.get("Strict-Transport-Security", ""), "the relay asks for HTTPS from then on")
    r = call(api + "sessions", token=token, extra={"Origin": "https://example.org"})
    check(r.status == 403 and r.error() == "origin", "a page of a browser is refused (%s)" % r)
    # Another method is refused by the relay, or before it by the server or its firewall.
    r = call(api + "sessions", "PATCH", token)
    check((r.status == 405 and r.error() == "method") or (r.status in (403, 405, 501) and not r.json),
          "another method is refused (%s)" % r)
    r = call(api + "nowhere", token=token)
    check(r.status == 404 and r.error() == "route", "an unknown route answers 404 (%s)" % r)
    # The server of PHP of the tests reads no .htaccess: the files are checked on the hosting alone. A file
    # is served when its source comes back, or when PHP runs it on its own (an empty answer).
    if not loopback:
        served = []
        for name in ("relay.php", "schema.sql", "config.sample.php", ".htaccess"):
            r = call(base + name, follow=True)
            source = local_file(name)
            if r.status == 200 and (r.raw == source or not r.raw.strip() or (source and source[:200] in r.raw)):
                served.append(name)
            elif r.status not in (200, 403, 404):
                served.append("%s (%s)" % (name, r))
        check(not served, "no file of the relay is served but index.php" + (": " + ", ".join(served) if served else ""))

    if operator:
        r = call(api + "status", extra={"X-Training-Operator": operator})
        schema = expected_schema()
        check(r.status == 200 and (not schema or r.json.get("schema") == schema) and
              r.json.get("installations", 0) >= 1 and r.json.get("require_grant") is True and
              (a.master is None or r.json.get("masters", 0) >= 1),
              "the operator reads the counts of the relay, schema %s, grants required, %s master(s) named (%s)" %
              (r.json.get("schema"), r.json.get("masters", 0), r))
        r = call(api + "status", extra={"X-Training-Operator": secrets.token_hex(32)})
        check(r.status == 401 and r.error() == "operator", "another token reads nothing (%s)" % r)

    def close(sid, what):
        # The session goes whatever the answer of its creation was, lost or not, and the relay reports it closed.
        r = call(api + "sessions/" + sid, "DELETE", token)
        check(r.status in (200, 404), "%s is closed (%s)" % (what, r))
        r = call(api + "sessions/" + sid, token=token)
        check(r.status == 404 or r.json.get("state") == "closed",
              "the relay reports %s closed (%s, state %s)" % (what, r, r.json.get("state")))

    # Each session is named here, so that it is closed even when the answer of its creation is lost.
    session = {"lookup": secrets.token_hex(16), "join": secrets.token_hex(32),
               "description": base64.b64encode(b"check of the relay").decode(), "id": secrets.token_hex(16)}
    r = call(api + "sessions", "POST", token, session)
    check(r.status == 403 and r.error() == "grant", "a session needs a grant of the operator (%s)" % r)
    if r.status != 403:
        close(session["id"], "the session created without grant")
    if grant and a.master:
        # A relay bound to its masters refuses, even with a grant, a session of an infrastructure it does not serve.
        sid = secrets.token_hex(16)
        r = call(api + "sessions", "POST", token, dict(session, grant=grant, id=sid))
        check(r.status == 403 and r.error() == "infrastructure",
              "a session of another infrastructure is refused despite the grant (%s)" % r)
        if r.status != 403:
            close(sid, "the session of another infrastructure")
        lookup, join = infrastructure(a.master)
        session = dict(session, lookup=lookup, join=join)
    if grant:
        sid = secrets.token_hex(16)
        r = call(api + "sessions", "POST", token, dict(session, grant=grant, id=sid))
        check(r.status == 200 and r.json.get("session") == sid, "the grant of the operator creates a session (%s)" % r)
        try:
            # A chunk of the largest size the relay takes crosses the server, its firewall and PHP both ways,
            # as the states of a model do in a session.
            objects = api + "sessions/" + sid + "/objects/" + secrets.token_hex(16)
            data = os.urandom((8 << 20) + 4096)
            r = call(objects + "/chunks/0", "PUT", token, data, attempts=1)
            check(r.status == 200 and r.json.get("bytes") == len(data),
                  "a chunk of 8 MiB and 4 KiB is written (%s)" % r)
            r = call(objects + "/chunks/0", token=token)
            check(r.status == 200 and r.raw == data, "the chunk is read back byte for byte (%s)" % r)
            r = call(objects, "DELETE", token)
            check(r.status == 200, "the chunk is dropped (%s)" % r)
            # The poll of the owner and the removal of several keys pass the server and its firewall (0.10.0).
            r = call(api + "sessions/" + sid + "/poll?master=0&space=1", token=token)
            boxes = r.json.get("boxes") or [{}]
            check(r.status == 200 and boxes[0].get("box") == "master" and "members" in (r.json.get("space") or {}),
                  "the owner reads the box of its master and its room in one request (%s)" % r)
            r = call(api + "sessions/" + sid + "/bans", "POST", token, {"keys": [secrets.token_hex(16)]})
            check(r.status == 200 and r.json.get("removed") == 0, "the owner removes several keys at once (%s)" % r)
        finally:
            close(sid, "the session of the check")
    print("%s: %d failure(s)" % ("FAILED" if failures else "PASSED", failures))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
