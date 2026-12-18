# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
"""
Checks the rights and the bounds of the relay of Albireo-Training against a running relay:
    python3 test_relay.py http://127.0.0.1:8099/api/training/v1/ [scratch folder of serve.sh]
The owner of a session alone deposits in "all" and in the boxes of its members and reads "master"; a member deposits
in "master" and reads "all" and its own box; an installation that takes no part reads and writes nothing; a session
admits only the installations that show the key of its infrastructure, and a key its owner removed joins no more; an
installation holds a few keys per session at a time and a few more over its life, and a few open sessions; a member
stores a bounded share of a session, given back when its objects go, and members together the quota of a session,
its owner still writing; members writing at once in sessions of their own all get through; the directory lists the
sessions of an infrastructure under its lookup identifier and nothing without one; positions count within each
session; tokens are checked, sizes bounded, and a closed session takes nothing more while its messages stay
readable. A participant learns the room it has left; a refusal for lack of room, for the rate or for a busy database
gives the pause before a new attempt and names the limit that refused; the owner acknowledges the messages read,
deposits several messages and removes several keys at once, members drop several objects at once, and a participant
reads its boxes and its room in one poll; the directory of a revision a program holds comes back as 304. The object
of a member goes to the owner alone; a page of a browser, a method or a type of body the programs do not use are
refused, and no answer can be framed or run. With its scratch folder, the grants of the operator are checked
(signature, relay, installation, validity, revocation, bound of sessions), a grant revoked or an installation banned
closes their sessions, the operator reads the counts of the relay with its token, the installations are bounded, and
with TRAINING_GRANT_TOOL naming the program albireo-training-grant, a grant it issues creates a session. The relay
under test runs with the configuration of serve.sh, whose share of a member is 64 MiB and quota of a session 150
MiB; with its scratch folder, the settings a test changes (rate, reserves of the disk and of the database, bound of
the directory, a database out of reach) are checked too, with the gate before the database: what no program sends
refused before the base, the requests, the refusals out of form and the registrations of one address bounded, the
requests at once bounded, floods of garbage and of valid requests sent at once reaching the base within those bounds
alone, and the messages a member leaves its master unread bounded.
"""
import hashlib
import base64
import subprocess
import json
import os
import secrets
import struct
import sys
import time
import threading
import urllib.error
import urllib.request

from check_hosted import infrastructure

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8099/api/training/v1/"
WORK = sys.argv[2] if len(sys.argv) > 2 else None
failures = 0
last_headers = {}


def check(ok, what):
    global failures
    print(("ok   " if ok else "FAIL ") + what)
    if not ok:
        failures += 1


def call(token, method, route, body=None, binary=False, extra=None):
    data = None
    headers = {"User-Agent": "test-relay"}
    if token is not None:
        headers["X-Training-Token"] = token
    if body is not None:
        data = body if binary else json.dumps(body).encode()
        headers["Content-Type"] = "application/octet-stream" if binary else "application/json"
    headers.update(extra or {})
    req = urllib.request.Request(BASE + "index.php/" + route, data=data, method=method, headers=headers)
    global last_headers
    try:
        with urllib.request.urlopen(req) as r:
            raw = r.read()
            last_headers = dict(r.headers)
            return r.status, raw if r.headers.get("Content-Type") == "application/octet-stream" else json.loads(raw)
    except urllib.error.HTTPError as e:
        last_headers = dict(e.headers)
        return e.code, json.loads(e.read() or b"{}")


def derived(token):
    # The identifier the relay gives the installation of a token.
    return hashlib.sha256(("installation|" + hashlib.sha256(token.encode()).hexdigest()).encode()).hexdigest()[:32]


def sql(query):
    # A statement on the base of the relay of the tests, through the socket of serve.sh; None without it.
    socket = os.path.join(WORK, "mysql.sock") if WORK else ""
    if not socket or not os.path.exists(socket):
        return None
    r = subprocess.run(["mariadb", "--no-defaults", "-S", socket, "-uroot", "-N", "training", "-e", query],
                       capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def from_other_address(token, route, extra=None, method="GET", body=None):
    # A request from 127.0.0.2, which the relay of the tests takes for another computer.
    import http.client
    host, port = BASE.split("//", 1)[1].split("/", 1)[0].split(":")
    c = http.client.HTTPConnection(host, int(port), timeout=30, source_address=("127.0.0.2", 0))
    headers = {"User-Agent": "test-relay", "X-Training-Token": token}
    headers.update(extra or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        headers["Content-Type"] = "application/json"
    c.request(method, "/" + BASE.split("//", 1)[1].split("/", 1)[1] + "index.php/" + route, body=data,
              headers=headers)
    r = c.getresponse()
    raw = r.read()
    c.close()
    return r.status, json.loads(raw or b"{}")


def fresh_minute():
    # The counters of a minute: a check that counts them starts with at least 20 seconds of its minute left.
    if 60 - time.time() % 60 < 20:
        time.sleep(61 - time.time() % 60)


def override(values):
    # serve.sh merges overrides.json of its scratch folder into the settings, at each request.
    path = os.path.join(WORK, "overrides.json")
    if values:
        with open(path + ".tmp", "w") as f:
            json.dump(values, f)
        os.replace(path + ".tmp", path)
    elif os.path.exists(path):
        os.remove(path)


def batch(records):
    # The body of a deposit of several messages: the name of each box and each message, with their lengths.
    out = b""
    for box, blob in records:
        out += bytes([len(box)]) + box.encode() + struct.pack(">I", len(blob)) + blob
    return out


def installation():
    t = secrets.token_hex(32)
    status, j = call(t, "POST", "installations")
    assert status == 200, j
    return t


master, student, outsider = installation(), installation(), installation()
check(call(None, "GET", "sessions")[0] == 401, "a request without token is refused")
check(call(secrets.token_hex(32), "GET", "sessions")[0] == 401, "an unknown token is refused")
check(call("A" * 64, "POST", "installations")[0] == 401, "a token in upper case is refused")

# The infrastructure of the test: where its sessions are listed and the key that writes to them, both
# derived from the fingerprint of its master in the component.
join_key = secrets.token_bytes(32)
join_hash = hashlib.sha256(join_key).hexdigest()
lookup = secrets.token_hex(16)
JOIN = join_key.hex()


def body(**extra):
    b = {"lookup": lookup, "join": join_hash, "description": "eA=="}
    b.update(extra)
    return b


def joining(key):
    return {"key_id": key, "join_key": JOIN}


def hear(owner, session, key):
    # The owner writes to the box of a key, whose installation then stores objects in the session (schema 8).
    return call(owner, "POST", "sessions/%s/boxes/s.%s" % (session, key), b"accepted", True)[0]


check(call(master, "POST", "sessions", {"lookup": lookup, "description": base64.b64encode(b"x").decode()})[0] == 400,
      "a session needs the hash of the key that writes to it")
status, j = call(master, "POST", "sessions", body(description=base64.b64encode(b"signed description").decode()))
check(status == 200 and len(j["session"]) == 32, "a session is created")
s = j["session"]
check(call(master, "POST", "sessions", {"join": join_hash, "description": "eA=="})[0] == 400,
      "a session needs the lookup identifier of its infrastructure")
check(call(master, "POST", "sessions", body(description=["not", "text"]))[0] == 400,
      "a description that is not text is refused")
named = secrets.token_hex(16)
status, j = call(master, "POST", "sessions", body(id=named))
check(status == 200 and j["session"] == named, "a master names its session")
check(call(outsider, "POST", "sessions", body(id=named))[0] == 409, "a name already taken is refused")
check(call(master, "POST", "sessions", body(id=named.upper()))[0] == 400 and
      call(master, "POST", "sessions", body(id="../x"))[0] == 400,
      "a name outside the form is refused")
check(call(master, "DELETE", "sessions/%s" % named)[0] == 200, "the named session closes")
status, j = call(outsider, "GET", "sessions?lookup=" + lookup)
check(status == 200 and s in [x["session"] for x in j["sessions"]], "the lookup identifier finds the session")
# The directory of the revision a program holds comes back as 304, without its descriptions; a session created or
# closed gives another revision (0.10.0).
tag = last_headers.get("ETag", "")
held = call(outsider, "GET", "sessions?lookup=" + lookup, extra={"If-None-Match": tag})[0]
created = call(master, "POST", "sessions", body())[1]["session"]
after_creation = call(outsider, "GET", "sessions?lookup=" + lookup, extra={"If-None-Match": tag})
created_tag = last_headers.get("ETag", "")
call(master, "DELETE", "sessions/%s" % created)
after_close = call(outsider, "GET", "sessions?lookup=" + lookup, extra={"If-None-Match": created_tag})[0]
other_tag = call(outsider, "GET", "sessions?lookup=" + lookup, extra={"If-None-Match": '"' + "0" * 32 + '"'})[0]
check(len(tag) == 34 and held == 304 and after_creation[0] == 200 and
      created in [x["session"] for x in after_creation[1]["sessions"]] and created_tag != tag and after_close == 200 and
      other_tag == 200,
      "the directory of the revision a program holds comes back as 304, a session created or closed changing it")
status, j = call(outsider, "GET", "sessions")
check(status == 200 and j["sessions"] == [], "without a lookup identifier the relay lists nothing")
status, j = call(outsider, "GET", "sessions?lookup=" + secrets.token_hex(16))
check(status == 200 and j["sessions"] == [], "another infrastructure lists none of these sessions")
for extra in call(master, "GET", "sessions?lookup=" + lookup)[1]["sessions"]:
    if extra["session"] != s:
        call(master, "DELETE", "sessions/%s" % extra["session"])

key = secrets.token_hex(16)
check(call(student, "POST", "sessions/%s/members" % s, {"key_id": key})[0] == 403 and
      call(student, "POST", "sessions/%s/members" % s, {"key_id": key, "join_key": secrets.token_hex(32)})[0] == 403,
      "without the key of its infrastructure nobody joins")
check(call(student, "POST", "sessions/%s/members" % s, {"key_id": key, "join_key": join_key.hex()})[0] == 200,
      "a student joins with its key and the key of its infrastructure")
check(call(outsider, "POST", "sessions/%s/members" % s, {"key_id": key, "join_key": join_key.hex()})[0] == 409,
      "another installation cannot take its key")
check(call(master, "POST", "sessions/%s/members" % s, {"key_id": secrets.token_hex(16), "join_key": join_key.hex()})[0]
      == 409, "the owner is no member")
excluded = secrets.token_hex(16)
call(outsider, "POST", "sessions/%s/members" % s, {"key_id": excluded, "join_key": join_key.hex()})
check(call(master, "DELETE", "sessions/%s/members/%s" % (s, excluded))[0] == 200 and
      call(outsider, "POST", "sessions/%s/members" % s, {"key_id": excluded, "join_key": join_key.hex()})[0] == 403,
      "a key the owner removed joins no more")
check(call(outsider, "GET", "sessions/%s/boxes/all?after=0" % s)[0] == 403, "and its installation reads nothing more")

check(call(master, "POST", "sessions/%s/boxes/all" % s, b"broadcast", True)[0] == 200, "the owner deposits in all")
check(call(student, "POST", "sessions/%s/boxes/all" % s, b"x", True)[0] == 403, "a member does not")
check(call(student, "POST", "sessions/%s/boxes/master" % s, b"update", True)[0] == 200, "a member deposits in master")
check(call(outsider, "POST", "sessions/%s/boxes/master" % s, b"x", True)[0] == 403, "an outsider does not")
check(call(student, "PUT", "sessions/%s/objects/%s/chunks/0" % (s, secrets.token_hex(16)), b"early", True)[1]
      .get("error") == "unheard", "a member stores no object before its master wrote to it")
check(call(master, "POST", "sessions/%s/boxes/s.%s" % (s, key), b"acceptance", True)[0] == 200,
      "the owner deposits in the box of a member")
status, j = call(student, "GET", "sessions/%s/boxes/all?after=0" % s)
check(status == 200 and [base64.b64decode(m[1]) for m in j["messages"]] == [b"broadcast"], "a member reads all")
status, j = call(student, "GET", "sessions/%s/boxes/s.%s?after=0" % (s, key))
check(status == 200 and len(j["messages"]) == 1, "and its own box")
check(call(outsider, "GET", "sessions/%s/boxes/all?after=0" % s)[0] == 403, "an outsider reads nothing")
check(call(student, "GET", "sessions/%s/boxes/master?after=0" % s)[0] == 403, "a member does not read master")
status, j = call(master, "GET", "sessions/%s/boxes/master?after=0" % s)
check(status == 200 and len(j["messages"]) == 1, "the owner reads master")
position = j["messages"][0][0]
status, j = call(master, "GET", "sessions/%s/boxes/master?after=%d" % (s, position))
check(status == 200 and j["messages"] == [], "after a position, only what follows")
check(call(master, "GET", "sessions/%s/boxes/other" % s)[0] == 400, "boxes are closed")

obj = secrets.token_hex(16)
check(call(student, "PUT", "sessions/%s/objects/%s/chunks/0" % (s, obj), b"chunk-0", True)[0] == 200,
      "a member writes a chunk")
check(call(master, "PUT", "sessions/%s/objects/%s/chunks/1" % (s, obj), b"x", True)[0] == 403,
      "nobody else writes into its object")
status, raw = call(master, "GET", "sessions/%s/objects/%s/chunks/0" % (s, obj))
check(status == 200 and raw == b"chunk-0", "the owner reads it")
check(call(outsider, "GET", "sessions/%s/objects/%s/chunks/0" % (s, obj))[0] == 403, "an outsider does not")
check(call(student, "PUT", "sessions/%s/objects/%s/chunks/0" % (s, "../" + obj[3:]), b"x", True)[0] in (400, 404),
      "an object is named by its identifier only")
check(call(student, "PUT", "sessions/%s/objects/%s/chunks/0" % (s, secrets.token_hex(16)),
           b"x" * ((8 << 20) + 5000), True)[0] == 413, "a chunk beyond its bound is refused")
check(call(outsider, "DELETE", "sessions/%s/objects/%s" % (s, obj))[0] == 403, "an outsider drops nothing")
status, j = call(master, "DELETE", "sessions/%s/objects/%s" % (s, obj))
check(status == 200 and j["removed"] == 1, "the owner drops an object")
check(call(master, "GET", "sessions/%s/objects/%s/chunks/0" % (s, obj))[0] == 404, "which is gone")

check(call(student, "PUT", "sessions/%s/objects/%s/chunks/512" % (s, secrets.token_hex(16)), b"x", True)[0] == 400,
      "a chunk beyond the number an object may hold is refused")

# An installation whose answered key the owner removes takes what it stored with it, a key its owner never answered
# beside it keeping nothing, and stores nothing more (schema 8).
racer, race_owner = installation(), installation()
racer_heard, racer_quiet = secrets.token_hex(16), secrets.token_hex(16)
rs = call(race_owner, "POST", "sessions", body())[1]["session"]
call(racer, "POST", "sessions/%s/members" % rs, joining(racer_heard))
call(racer, "POST", "sessions/%s/members" % rs, joining(racer_quiet))
hear(race_owner, rs, racer_heard)
stored = secrets.token_hex(16)
first_put = call(racer, "PUT", "sessions/%s/objects/%s/chunks/0" % (rs, stored), b"q" * 1000, True)[0]
call(race_owner, "DELETE", "sessions/%s/members/%s" % (rs, racer_heard))
later_put = call(racer, "PUT", "sessions/%s/objects/%s/chunks/0" % (rs, secrets.token_hex(16)), b"q" * 1000, True)[1]
check(first_put == 200 and call(race_owner, "GET", "sessions/%s/objects/%s/chunks/0" % (rs, stored))[0] == 404 and
      later_put.get("error") == "unheard",
      "a key its owner answered then removed takes what its installation stored, a key never answered keeping "
      "nothing, and stores nothing more")
# A member that leaves an answered key itself before its exclusion: nobody takes the key up, and the removal of
# the owner takes the objects its installation stored, its messages kept for the master (schema 8).
quitter, taker = installation(), installation()
quitter_key = secrets.token_hex(16)
call(quitter, "POST", "sessions/%s/members" % rs, joining(quitter_key))
hear(race_owner, rs, quitter_key)
kept_object = secrets.token_hex(16)
stored_put = call(quitter, "PUT", "sessions/%s/objects/%s/chunks/0" % (rs, kept_object), b"r" * 1000, True)[0]
call(quitter, "POST", "sessions/%s/boxes/master" % rs, b"last words", True)
left = call(quitter, "DELETE", "sessions/%s/members/%s" % (rs, quitter_key))
taken_up = call(taker, "POST", "sessions/%s/members" % rs, joining(quitter_key))
before = call(race_owner, "GET", "sessions/%s/objects/%s/chunks/0" % (rs, kept_object))[0]
call(race_owner, "DELETE", "sessions/%s/members/%s" % (rs, quitter_key))
after = call(race_owner, "GET", "sessions/%s/objects/%s/chunks/0" % (rs, kept_object))[0]
status, j = call(race_owner, "GET", "sessions/%s/boxes/master?after=0" % rs)
words = [base64.b64decode(m[1]) for m in j.get("messages", [])] if status == 200 else []
check(stored_put == 200 and left[0] == 200 and left[1].get("removed") == 1 and taken_up[0] == 403 and
      taken_up[1].get("error") == "banned" and before == 200 and after == 404 and b"last words" in words,
      "a key its member left after its owner answered it joins no more, and its removal by the owner takes what "
      "its installation stored, its messages kept")
call(race_owner, "DELETE", "sessions/%s" % rs)

# Positions count within each session.
other = installation()
status, j = call(other, "POST", "sessions", body())
p = j["session"]
first = call(other, "POST", "sessions/%s/boxes/all" % p, b"one", True)[1]["position"]
second = call(other, "POST", "sessions/%s/boxes/all" % p, b"two", True)[1]["position"]
check(first == 1 and second == 2, "positions count within each session")

# A few keys per installation and a few open sessions per installation.
taken = [call(student, "POST", "sessions/%s/members" % p, joining(secrets.token_hex(16)))[0] for _ in range(5)]
check(taken[:4] == [200] * 4 and taken[4] == 409, "an installation holds four keys of a session at most")
opened = [call(other, "POST", "sessions", body()) for _ in range(8)]
check([o[0] for o in opened[:7]] == [200] * 7 and opened[7][0] == 409,
      "an installation holds eight open sessions at most, a limit that waiting does not lift")
for o in opened[:7]:
    call(other, "DELETE", "sessions/%s" % o[1]["session"])

# Keys left count too: an installation joins a session with sixteen keys over its life.
cycler = installation()
used = 0
refused = None
for round_ in range(5):
    keys = [secrets.token_hex(16) for _ in range(4)]
    codes = [call(cycler, "POST", "sessions/%s/members" % p, joining(k))[0] for k in keys]
    used += codes.count(200)
    if 403 in codes:
        refused = used
        break
    for k in keys:
        call(cycler, "DELETE", "sessions/%s/members/%s" % (p, k))
check(refused == 16, "an installation joins a session with sixteen keys over its life, then for good no more")

# A key that the owner removes still reads and empties its own box, where its exclusion waits, and
# nothing else of the session.
removed = installation()
removed_key = secrets.token_hex(16)
call(removed, "POST", "sessions/%s/members" % p, joining(removed_key))
call(removed, "POST", "sessions/%s/boxes/master" % p, b"request", True)
excluded_at = call(other, "POST", "sessions/%s/boxes/s.%s" % (p, removed_key), b"exclusion", True)[1]["position"]
check(call(other, "DELETE", "sessions/%s/members/%s" % (p, removed_key))[0] == 200, "the owner removes a key")
status, j = call(removed, "GET", "sessions/%s/boxes/s.%s?after=0" % (p, removed_key))
check(status == 200 and [base64.b64decode(m[1]) for m in j["messages"]] == [b"exclusion"],
      "the key removed reads its exclusion in its own box")
check(call(removed, "DELETE", "sessions/%s/boxes/s.%s?through=%d" % (p, removed_key, excluded_at))[1]["removed"] == 1,
      "and removes it once read")
check(call(removed, "GET", "sessions/%s/boxes/all?after=0" % p)[0] == 403 and
      call(removed, "POST", "sessions/%s/boxes/master" % p, b"more", True)[0] == 403 and
      call(removed, "POST", "sessions/%s/members" % p, joining(removed_key))[0] == 403,
      "a key removed reads nothing else, writes nothing and joins no more")
check(call(outsider, "GET", "sessions/%s/boxes/s.%s?after=0" % (p, removed_key))[0] == 403,
      "the box of a key removed stays closed to the other installations")

# A member stores at most its share of a session, given back when its objects go.
member = installation()
member_key = secrets.token_hex(16)
call(member, "POST", "sessions/%s/members" % p, joining(member_key))
hear(other, p, member_key)
big = secrets.token_hex(16)
chunk = b"z" * (8 << 20)
codes = [call(member, "PUT", "sessions/%s/objects/%s/chunks/%d" % (p, big, n), chunk, True)[0] for n in range(9)]
check(codes[:7] == [200] * 7 and codes[8] == 507, "a member stores at most its share of a session")
check(last_headers.get("Retry-After") == "120", "a refusal for lack of room gives the pause before a new attempt")
check(call(other, "POST", "sessions/%s/boxes/all" % p, b"x" * 1000, True)[0] == 200,
      "the owner still writes in its session")
call(member, "DELETE", "sessions/%s/objects/%s" % (p, big))
check(call(member, "PUT", "sessions/%s/objects/%s/chunks/0" % (p, secrets.token_hex(16)), chunk, True)[0] == 200,
      "the share comes back once its objects go")
call(other, "DELETE", "sessions/%s" % p)

# Members together store at most the quota of a session, the bytes of its owner apart: members that fill
# it leave its owner able to write, and what the owner drops gives the room back.
owner = installation()
q = call(owner, "POST", "sessions", body())[1]["session"]
fillers = [installation() for _ in range(3)]
objects = [secrets.token_hex(16) for _ in fillers]
filler_keys = [secrets.token_hex(16) for _ in fillers]
refused = []
for f, o, k in zip(fillers, objects, filler_keys):
    call(f, "POST", "sessions/%s/members" % q, joining(k))
    hear(owner, q, k)
    for n in range(7):
        status = call(f, "PUT", "sessions/%s/objects/%s/chunks/%d" % (q, o, n), chunk, True)
        if status[0] != 200:
            refused.append(status[1].get("error"))
check(refused and set(refused) == {"session_quota"}, "members fill a session up to its quota")
check(call(owner, "POST", "sessions/%s/boxes/all" % q, b"x" * 1000, True)[0] == 200 and
      call(owner, "PUT", "sessions/%s/objects/%s/chunks/0" % (q, secrets.token_hex(16)), chunk, True)[0] == 200,
      "the owner of a full session still writes in it")
call(owner, "DELETE", "sessions/%s/objects/%s" % (q, objects[0]))
check(call(fillers[2], "PUT", "sessions/%s/objects/%s/chunks/0" % (q, secrets.token_hex(16)), chunk, True)[0] == 200,
      "a member writes again once the owner drops objects")
# Members that fill the session with messages, one of them then removed by the owner: what it stored goes
# with it.
writer = installation()
call(writer, "POST", "sessions/%s/members" % q, joining(secrets.token_hex(16)))
for f in fillers:
    for _ in range(400):
        if call(f, "POST", "sessions/%s/boxes/master" % q, b"w" * (1 << 19), True)[0] != 200:
            break
full_before = call(writer, "POST", "sessions/%s/boxes/master" % q, b"x" * 1000, True)[0]
call(owner, "DELETE", "sessions/%s/members/%s" % (q, filler_keys[1]))
check(full_before == 507 and call(writer, "POST", "sessions/%s/boxes/master" % q, b"x" * 1000, True)[0] == 200,
      "what a member stored goes with it when the owner removes it")
call(owner, "DELETE", "sessions/%s" % q)

# Members that join and write for the first time at once, each in a session of its own, all get through: a
# transaction that a deadlock of the database rolls back runs again.
owners = [installation() for _ in range(12)]
spread = [call(o, "POST", "sessions", body())[1]["session"] for o in owners]
failed = []
for round_ in range(5):
    newcomers = [installation() for _ in owners]
    barrier = threading.Barrier(len(owners))

    def first_writes(i):
        barrier.wait()
        newcomer_key = secrets.token_hex(16)
        codes = (call(newcomers[i], "POST", "sessions/%s/members" % spread[i], joining(newcomer_key))[0],
                 call(newcomers[i], "POST", "sessions/%s/boxes/master" % spread[i], b"m" * 100, True)[0],
                 hear(owners[i], spread[i], newcomer_key),
                 call(newcomers[i], "PUT", "sessions/%s/objects/%s/chunks/0" % (spread[i], secrets.token_hex(16)),
                      b"c" * 5000, True)[0])
        if codes != (200, 200, 200, 200):
            failed.append(codes)

    threads = [threading.Thread(target=first_writes, args=(i,)) for i in range(len(owners))]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
check(not failed, "members that write at once, each in a session of its own, all get through")
for o, q in zip(owners, spread):
    call(o, "DELETE", "sessions/%s" % q)

# The room a participant has left, the acknowledgments and the batches of a master.
space_owner, space_member, space_outsider = installation(), installation(), installation()
sp = call(space_owner, "POST", "sessions", body())[1]["session"]
space_key = secrets.token_hex(16)
call(space_member, "POST", "sessions/%s/members" % sp, joining(space_key))
hear(space_owner, sp, space_key)
# The member reads the answer of its owner, which leaves its box.
accepted = call(space_member, "GET", "sessions/%s/boxes/s.%s?after=0" % (sp, space_key))[1]["messages"]
call(space_member, "DELETE", "sessions/%s/boxes/s.%s?through=%d" % (sp, space_key, accepted[-1][0]))
status, room = call(space_member, "GET", "sessions/%s/space" % sp)
check(status == 200 and room["objects"] == 64 << 20 and room["messages"] <= 64 << 20 and
      room["member_limit"] == 64 << 20 and room["members"] == 150 << 20, "a member learns the room of its share")
call(space_member, "PUT", "sessions/%s/objects/%s/chunks/0" % (sp, secrets.token_hex(16)), b"r" * 100000, True)
status, room = call(space_member, "GET", "sessions/%s/space" % sp)
check(status == 200 and room["objects"] == (64 << 20) - 100000, "the room follows what the member stores")
status, room = call(space_owner, "GET", "sessions/%s/space" % sp)
check(status == 200 and room["members"] == (150 << 20) - 100000, "the owner learns the room of its members")
check(call(space_outsider, "GET", "sessions/%s/space" % sp)[0] == 403, "an outsider learns nothing of it")

positions = [call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"m%d" % i, True)[1]["position"]
             for i in range(5)]
check(call(space_member, "DELETE", "sessions/%s/boxes/master?through=%d" % (sp, positions[-1]))[0] == 403 and
      call(space_member, "DELETE", "sessions/%s/boxes/all?through=%d" % (sp, positions[-1]))[0] == 403,
      "a member acknowledges neither the box of the master nor the box of all")
status, j = call(space_owner, "DELETE", "sessions/%s/boxes/master?through=%d" % (sp, positions[2]))
left = call(space_owner, "GET", "sessions/%s/boxes/master?after=0" % sp)[1]["messages"]
check(status == 200 and j["removed"] == 3 and [m[0] for m in left] == positions[3:],
      "the owner removes the messages it read, up to a position")
check(call(space_owner, "DELETE", "sessions/%s/boxes/master?through=x" % sp)[0] == 400, "a position is a number")

status, j = call(space_owner, "POST", "sessions/%s/boxes" % sp,
                 batch([("s." + space_key, b"key copy"), ("all", b"broadcast"), ("s." + secrets.token_hex(16), b"x")]),
                 True)
check(status == 200 and j["last"] == j["first"] + 2, "the owner deposits several messages at once")
own = call(space_member, "GET", "sessions/%s/boxes/s.%s?after=0" % (sp, space_key))[1]["messages"]
check([base64.b64decode(m[1]) for m in own] == [b"key copy"] and own[0][0] == j["first"],
      "each message reaches its box, at consecutive positions")
check(call(space_member, "POST", "sessions/%s/boxes" % sp, batch([("all", b"x")]), True)[0] == 403,
      "a member deposits no batch")
check(call(space_owner, "POST", "sessions/%s/boxes" % sp, batch([("master", b"x")]), True)[0] == 400 and
      call(space_owner, "POST", "sessions/%s/boxes" % sp, batch([("all", b"x")])[:-1], True)[0] == 400 and
      call(space_owner, "POST", "sessions/%s/boxes" % sp, b"", True)[0] == 400,
      "a batch holds whole records for the boxes of all and of the students")
status, j = call(space_member, "DELETE", "sessions/%s/boxes/s.%s?through=%d" % (sp, space_key, own[0][0]))
check(status == 200 and j["removed"] == 1 and
      call(space_member, "GET", "sessions/%s/boxes/s.%s?after=0" % (sp, space_key))[1]["messages"] == [],
      "a member acknowledges its own box")

mine = [secrets.token_hex(16) for _ in range(3)]
for o in mine:
    call(space_member, "PUT", "sessions/%s/objects/%s/chunks/0" % (sp, o), b"d" * 5000, True)
theirs = secrets.token_hex(16)
call(space_owner, "PUT", "sessions/%s/objects/%s/chunks/0" % (sp, theirs), b"o" * 5000, True)
status, j = call(space_member, "POST", "sessions/%s/objects" % sp, {"drop": mine + [theirs, secrets.token_hex(16)]})
check(status == 200 and j["dropped"] == 3 and
      call(space_owner, "GET", "sessions/%s/objects/%s/chunks/0" % (sp, theirs))[0] == 200,
      "a member drops several of its objects at once, and those of others stay")
# A chunk is served with the uploader of its object read in the same statement (0.12.0): a chunk whose object has
# no row is no chunk.
stray = secrets.token_hex(16)
if sql("INSERT INTO tr_chunks (session, object, idx, bytes) VALUES ('%s', '%s', 0, 10)" % (sp, stray)) is not None:
    check(call(space_member, "GET", "sessions/%s/objects/%s/chunks/0" % (sp, stray))[0] == 404 and
          call(space_owner, "GET", "sessions/%s/objects/%s/chunks/0" % (sp, stray))[0] == 404,
          "a chunk whose object has no row is served to no one")
    sql("DELETE FROM tr_chunks WHERE session = '%s' AND object = '%s'" % (sp, stray))
check(call(space_member, "POST", "sessions/%s/objects" % sp, {"drop": ["x"]})[0] == 400 and
      call(space_member, "POST", "sessions/%s/objects" % sp, {"drop": [secrets.token_hex(16)] * 257})[0] == 400,
      "a batch of removals names at most 256 objects by their identifiers")

# The poll of a participant, in one request (0.10.0): a member reads its own box and the box of all after their
# positions, with its room, as GET boxes and GET space give them; the owner reads the box of the master and its room;
# a box the caller may not read is told refused and the others given; a poll that reads nothing is refused.
check(last_headers.get("X-Training-Relay") == "poll, bans", "every answer names the routes of this version")
call(space_owner, "POST", "sessions/%s/boxes/s.%s" % (sp, space_key), b"for the member", True)
posted = call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"for the master", True)[1]["position"]
own_read = call(space_member, "GET", "sessions/%s/boxes/s.%s?after=0" % (sp, space_key))[1]["messages"]
all_read = call(space_member, "GET", "sessions/%s/boxes/all?after=0" % sp)[1]["messages"]
room = call(space_member, "GET", "sessions/%s/space" % sp)[1]
status, j = call(space_member, "GET", "sessions/%s/poll?key=%s&own=0&all=0&space=1" % (sp, space_key))
boxes = j.get("boxes", [])
check(status == 200 and j.get("state") == "open" and [x.get("box") for x in boxes] == ["s." + space_key, "all"] and
      boxes[0].get("messages") == own_read and boxes[1].get("messages") == all_read and len(own_read) == 1 and
      boxes[0].get("more") is False and j.get("space") == room,
      "a member reads its own box, the box of all and its room in one request")
status, j = call(space_member, "GET", "sessions/%s/poll?key=%s&own=%d&all=%d" %
                 (sp, space_key, own_read[-1][0], all_read[-1][0]))
check(status == 200 and [x.get("messages") for x in j.get("boxes", [])] == [[], []] and "space" not in j,
      "after their positions, a poll reads what follows alone")
master_read = call(space_owner, "GET", "sessions/%s/boxes/master?after=0" % sp)[1]["messages"]
status, j = call(space_owner, "GET", "sessions/%s/poll?master=0&space=1" % sp)
check(status == 200 and [x.get("box") for x in j.get("boxes", [])] == ["master"] and
      j["boxes"][0].get("messages") == master_read and posted in [m[0] for m in master_read] and
      j.get("space") == call(space_owner, "GET", "sessions/%s/space" % sp)[1],
      "the owner reads the box of the master and its room in one request")
status, j = call(space_member, "GET", "sessions/%s/poll?key=%s&own=0&master=0" % (sp, space_key))
check(status == 200 and [x.get("refused") for x in j.get("boxes", [])] == [None, "box"] and
      j["boxes"][0].get("messages") == own_read,
      "a box the caller may not read is told refused, the others given")
status, j = call(space_outsider, "GET", "sessions/%s/poll?all=0&space=1" % sp)
check(status == 403 and j.get("error") == "box", "a poll that reads nothing is refused")
second_member = installation()
call(second_member, "POST", "sessions/%s/members" % sp, joining(secrets.token_hex(16)))
status, j = call(second_member, "GET", "sessions/%s/poll?key=%s&own=0&all=0" % (sp, space_key))
owner_poll = call(space_owner, "GET", "sessions/%s/poll?key=%s&own=0&master=0" % (sp, space_key))
check(status == 200 and [x.get("refused") for x in j.get("boxes", [])] == ["box", None] and
      j["boxes"][1].get("messages") == all_read and owner_poll[0] == 200 and
      [x.get("refused") for x in owner_poll[1].get("boxes", [])] == ["box", None],
      "a member polls the box of another member's key in vain, and so does the owner, each reading its other box")
malformed = [call(space_member, "GET", "sessions/%s/poll%s" % (sp, q)) for q in
             ("", "?key=" + space_key, "?key=xyz&own=0", "?all=-1", "?all=0&space=2")]
check([m[0] for m in malformed] == [400] * 5 and all(m[1].get("error") == "poll" for m in malformed),
      "a poll names its boxes with their positions, and asks the room with 1")
status, j = call(space_member, "GET", "sessions/%s/boxes/all?after=%d" % (sp, 10 ** 15))
check(status == 200 and j["messages"] == [], "a position past the last one of the session reads nothing")

# The owner removes several keys in one request, each as DELETE members removes it: none joins again, a key no
# member held included; a member removes none, and a list holds 1 to 256 keys in their form (0.10.0).
banned_members = [installation() for _ in range(3)]
banned_keys = [secrets.token_hex(16) for _ in banned_members]
for i, k in zip(banned_members, banned_keys):
    call(i, "POST", "sessions/%s/members" % sp, joining(k))
call(space_owner, "POST", "sessions/%s/boxes/s.%s" % (sp, banned_keys[0]), b"your exclusion", True)
left_behind = call(banned_members[1], "POST", "sessions/%s/boxes/master" % sp, b"from a member", True)[1]["position"]
never_held = secrets.token_hex(16)
outsider_bans = call(space_outsider, "POST", "sessions/%s/bans" % sp, {"keys": banned_keys})
status, j = call(space_owner, "POST", "sessions/%s/bans" % sp, {"keys": banned_keys + [banned_keys[0], never_held]})
again = [call(i, "POST", "sessions/%s/members" % sp, joining(k))[0] for i, k in zip(banned_members, banned_keys)]
check(outsider_bans[0] == 403 and outsider_bans[1].get("error") == "owner" and
      status == 200 and j.get("removed") == 3 and again == [403] * 3 and
      call(installation(), "POST", "sessions/%s/members" % sp, joining(never_held))[0] == 403 and
      all(call(i, "GET", "sessions/%s/boxes/all?after=0" % sp)[0] == 403 for i in banned_members),
      "the owner removes several keys in one request, each for good, a key no member held included")
status, j = call(banned_members[0], "GET", "sessions/%s/poll?key=%s&own=0&all=0" % (sp, banned_keys[0]))
master_after = call(space_owner, "GET", "sessions/%s/boxes/master?after=%d" % (sp, left_behind - 1))[1]["messages"]
check(status == 200 and [x.get("refused") for x in j.get("boxes", [])] == [None, "box"] and
      [base64.b64decode(m[1]) for m in j["boxes"][0].get("messages", [])] == [b"your exclusion"] and
      left_behind not in [m[0] for m in master_after],
      "a key removed still reads its own box, where its exclusion waits, and what its installation left goes")
status, j = call(space_member, "POST", "sessions/%s/bans" % sp, {"keys": [space_key]})
bad = [call(space_owner, "POST", "sessions/%s/bans" % sp, b)[0] for b in
       ({"keys": [secrets.token_hex(16) for _ in range(257)]}, {"keys": []}, {"keys": ["xyz"]},
        {"keys": {"a": secrets.token_hex(16)}}, {"other": 1}, {"keys": ["0" * 32] * 2000})]
check(status == 403 and j.get("error") == "owner" and bad == [400] * 5 + [413] and
      call(space_member, "GET", "sessions/%s/space" % sp)[0] == 200,
      "a member removes no key, and a list holds 1 to 256 keys in their form")

if WORK:
    try:
        # A poll gives the messages of a box within the bounds of an answer, and says the box holds more.
        call(space_owner, "POST", "sessions/%s/boxes/all" % sp, b"first of two", True)
        call(space_owner, "POST", "sessions/%s/boxes/all" % sp, b"second of two", True)
        override({"collect_limit": 1})
        limited = call(space_member, "GET", "sessions/%s/poll?all=0" % sp)[1].get("boxes", [{}])[0]
        override({"collect_bytes": 1})
        bounded = call(space_member, "GET", "sessions/%s/poll?all=0" % sp)[1].get("boxes", [{}])[0]
        shared = call(space_member, "GET", "sessions/%s/poll?key=%s&own=0&all=0" % (sp, space_key))[1].get("boxes", [])
        check(len(shared) == 2 and len(shared[0].get("messages", [])) == 1 and shared[1].get("messages") == [] and
              shared[1].get("more") is True,
              "the boxes of a poll share the bound of its answer, which gives a first message beyond it once")
        override({})
        whole = call(space_member, "GET", "sessions/%s/poll?all=0" % sp)[1].get("boxes", [{}])[0]
        check(len(limited.get("messages", [])) == 1 and limited.get("more") is True and
              len(bounded.get("messages", [])) == 1 and bounded.get("more") is True and
              len(whole.get("messages", [])) >= 3 and whole.get("more") is False,
              "a poll gives the messages of a box within the bounds of an answer, and says the box holds more")
        override({"rate_per_minute": 3, "owner_rate_per_minute": 1000})
        fresh_minute()
        member_codes = [call(space_member, "GET", "sessions/%s/space" % sp)[0] for _ in range(8)]
        paused = last_headers.get("Retry-After", "")
        member_limit = last_headers.get("X-Training-Limit", "")
        owner_codes = [call(space_owner, "GET", "sessions/%s/space" % sp)[0] for _ in range(8)]
        check(429 in member_codes and paused.isdigit() and 1 <= int(paused) <= 80 and owner_codes == [200] * 8 and
              member_limit == "installation",
              "the master of an open session has a rate of its own, and a refusal for the rate gives its pause and "
              "names the rate of the installation")
        elsewhere = [call(space_owner, "GET", "sessions") for _ in range(6)]
        check(429 in [e[0] for e in elsewhere] and
              all(e[1].get("limit") == "installation" for e in elsewhere if e[0] == 429),
              "the requests of an owner beyond its session count against the common rate")
        override({"rate_per_minute": 100000, "owner_rate_per_minute": 2})
        owner_refused = [call(space_owner, "GET", "sessions/%s/space" % sp) for _ in range(4)]
        check(owner_refused[-1][0] == 429 and owner_refused[-1][1].get("limit") == "owner" and
              last_headers.get("X-Training-Limit") == "owner",
              "a refusal of the rate of the master of an open session names it")
        # Each key of a batch of removals counts against the rate of the owner, a batch taking half a minute of rate
        # at most, and a session keeps a bounded number of bans of keys no member held, past which a removal of such
        # a key writes nothing (0.10.0).
        override({"rate_per_minute": 100000, "owner_rate_per_minute": 10})
        fresh_minute()
        sql("DELETE FROM tr_rate")
        batches = [call(space_owner, "POST", "sessions/%s/bans" % sp,
                        {"keys": [secrets.token_hex(16) for _ in range(4)]}) for _ in range(3)]
        fresh_minute()
        sql("DELETE FROM tr_rate")
        largest = call(space_owner, "POST", "sessions/%s/bans" % sp,
                       {"keys": [secrets.token_hex(16) for _ in range(20)]})
        rest = [call(space_owner, "GET", "sessions/%s/space" % sp)[0] for _ in range(6)]
        check([b[0] for b in batches] == [200, 200, 429] and batches[2][1].get("limit") == "owner" and
              largest[0] == 200 and rest == [200] * 5 + [429],
              "each key of a batch of removals counts against the rate of the owner, a batch taking half a minute of "
              "rate at most")
        unheld = sql("SELECT COUNT(*) FROM tr_bans WHERE session = '%s' AND installation = ''" % sp)
        if unheld is not None:
            override({"rate_per_minute": 100000, "owner_rate_per_minute": 100000, "bans_per_session": int(unheld) + 2})
            past = [secrets.token_hex(16) for _ in range(4)]
            status, j = call(space_owner, "POST", "sessions/%s/bans" % sp, {"keys": past})
            kept = sql("SELECT COUNT(*) FROM tr_bans WHERE session = '%s' AND installation = ''" % sp)
            sql("DELETE FROM tr_joins")
            check(status == 200 and kept == str(int(unheld) + 2) and
                  call(installation(), "POST", "sessions/%s/members" % sp, joining(past[0]))[0] == 403 and
                  call(installation(), "POST", "sessions/%s/members" % sp, joining(past[3]))[0] == 200,
                  "a session keeps a bounded number of bans of keys no member held")
        override({"max_member_db_bytes": 1})
        status, j = call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"x", True)
        check(status == 507 and j.get("error") == "message_quota" and last_headers.get("Retry-After") == "120" and
              call(space_owner, "POST", "sessions/%s/boxes/all" % sp, b"x", True)[0] == 200 and
              call(space_member, "GET", "sessions/%s/space" % sp)[1]["messages"] == 0,
              "a member keeps a few MiB of messages in the rows of a session, its owner more")
        # The members a master has not answered keep together a bounded share of the rows of a session, and an
        # installation over the sessions it is a member of (0.12.0); the members answered and the owner write on.
        unanswered = installation()
        call(unanswered, "POST", "sessions/%s/members" % sp, joining(secrets.token_hex(16)))
        override({"max_session_unheard_db_bytes": 1})
        status, j = call(unanswered, "POST", "sessions/%s/boxes/master" % sp, b"xy", True)
        check(status == 507 and j.get("error") == "message_quota" and "not answered" in j.get("message", "") and
              call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"xy", True)[0] == 200 and
              call(space_owner, "POST", "sessions/%s/boxes/all" % sp, b"xy", True)[0] == 200,
              "the members their master has not answered keep a bounded share of the rows of a session")
        # Two members not answered share that bound, the members answered staying out of it.
        call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"xyz", True)
        first, second = installation(), installation()
        for member in (first, second):
            call(member, "POST", "sessions/%s/members" % sp, joining(secrets.token_hex(16)))
        if sql("SELECT 1") == "1":
            held = sql("SELECT COALESCE(SUM(u.db_bytes), 0) FROM tr_usage u WHERE u.session = '%s' AND "
                       "u.installation <> (SELECT owner FROM tr_sessions WHERE id = '%s') AND NOT EXISTS (SELECT 1 "
                       "FROM tr_members m WHERE m.session = u.session AND m.installation = u.installation AND "
                       "m.heard = 1)" % (sp, sp))
            if held is not None:
                override({"max_session_unheard_db_bytes": int(held) + 3})
            shared = [call(member, "POST", "sessions/%s/boxes/master" % sp, b"zw", True)[0]
                      for member in (first, second)]
            check(held is not None and shared == [200, 507], "the members their master has not answered share their "
                                                             "bound, the members answered staying out of it")
        override({"max_installation_db_bytes": 1})
        status, j = call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"xy", True)
        check(status == 507 and j.get("error") == "message_quota" and "in its sessions" in j.get("message", "") and
              call(space_owner, "POST", "sessions/%s/boxes/all" % sp, b"xy", True)[0] == 200,
              "an installation keeps a bounded share of the rows of the base over the sessions it is a member of")
        override({"members_per_session": 0})
        status, j = call(outsider, "POST", "sessions/%s/members" % sp, joining(secrets.token_hex(16)))
        check(status == 507 and j.get("error") == "members" and last_headers.get("Retry-After") == "120",
              "a session that holds its members gives the pause before a new attempt")
        override({"max_database_bytes": 1, "database_owner_margin": 1 << 40})
        status, j = call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"x", True)
        check(status == 507 and j.get("error") == "database" and last_headers.get("Retry-After") == "600" and
              call(space_owner, "POST", "sessions/%s/boxes/all" % sp, b"x", True)[0] == 200,
              "a database at its quota takes no more messages of the members, its owner keeping a margin")
        check(call(space_member, "GET", "sessions/%s/space" % sp)[1]["messages"] == 0,
              "and the room of the messages says it")
        override({"min_free_disk": 1 << 60})
        status, j = call(space_member, "PUT", "sessions/%s/objects/%s/chunks/0" % (sp, secrets.token_hex(16)),
                         b"x" * 100, True)
        check(status == 507 and j.get("error") == "disk" and
              call(space_member, "GET", "sessions/%s/space" % sp)[1]["objects"] == 0,
              "the storage folder keeps its reserve of free space")
        override({"directory_bytes": 1})
        status, j = call(space_outsider, "GET", "sessions?lookup=" + lookup)
        check(status == 200 and j["sessions"] and
              all(x["description"] == "" and x["bytes"] > 0 for x in j["sessions"]),
              "beyond the bound of an answer, the directory gives the size of each description")
        # The bytes of chunks an installation transfers in a day: a member reaches its bound and waits for the
        # next day, the owner of the session keeping a bound of its own; a transfer refused is not counted.
        override({"daily_transfer_bytes": 3000, "daily_owner_transfer_bytes": 100000})
        sql("DELETE FROM tr_transfer")
        # A chunk the relay refuses once counted, here in an object of another installation, gives its bytes back.
        owned = secrets.token_hex(16)
        call(space_owner, "PUT", "sessions/%s/objects/%s/chunks/0" % (sp, owned), b"o" * 10, True)
        foreign_put = call(space_member, "PUT", "sessions/%s/objects/%s/chunks/1" % (sp, owned), b"m" * 1000,
                           True)[0]
        call(space_owner, "DELETE", "sessions/%s/objects/%s" % (sp, owned))
        daily = secrets.token_hex(16)
        daily_codes = [call(space_member, "PUT", "sessions/%s/objects/%s/chunks/%d" % (sp, daily, n), b"d" * 1000,
                            True)[0] for n in range(4)]
        paused = last_headers.get("Retry-After", "")
        transfer_limit = last_headers.get("X-Training-Limit", "")
        refused_error = call(space_member, "PUT", "sessions/%s/objects/%s/chunks/9" % (sp, daily), b"d" * 1000,
                             True)[1].get("error")
        owner_read = call(space_owner, "GET", "sessions/%s/objects/%s/chunks/0" % (sp, daily))[0]
        override({"daily_transfer_bytes": 3000, "daily_owner_transfer_bytes": 500})
        owner_refused = call(space_owner, "GET", "sessions/%s/objects/%s/chunks/1" % (sp, daily))[0]
        transferred = sql("SELECT bytes FROM tr_transfer WHERE installation = '%s' AND day = %d" %
                          (derived(space_member), int(time.time()) // 86400))
        check(foreign_put == 403 and daily_codes == [200, 200, 200, 429] and refused_error == "daily_transfer" and
              transfer_limit == "transfer" and
              paused.isdigit() and 86400 - int(time.time()) % 86400 - 5 <= int(paused) <= 86400 + 600 and
              owner_read == 200 and owner_refused == 429 and transferred == "3000",
              "an installation transfers the bytes of chunks of its day, the owner of the session within its own "
              "bound, and waits for the next day; a chunk refused once counted gives its bytes back")
        call(space_member, "DELETE", "sessions/%s/objects/%s" % (sp, daily))
        # The members a session takes in an hour.
        override({"joins_per_session_hour": 1})
        sql("DELETE FROM tr_joins")
        # Attempts the session refuses give their count back: they cannot use up its hour.
        refused_joins = [call(outsider, "POST", "sessions/%s/members" % sp,
                              {"key_id": secrets.token_hex(16), "join_key": "00" * 32})[0] for _ in range(3)]
        first_join = call(outsider, "POST", "sessions/%s/members" % sp, joining(secrets.token_hex(16)))[0]
        status, j = call(outsider, "POST", "sessions/%s/members" % sp, joining(secrets.token_hex(16)))
        hour_pause = last_headers.get("Retry-After", "")
        joins_limit = last_headers.get("X-Training-Limit", "")
        counted = sql("SELECT SUM(count) FROM tr_joins WHERE session = '%s' AND source = ''" % sp)
        check(refused_joins == [403, 403, 403] and first_join == 200 and status == 429 and j.get("error") == "joins" and
              j.get("limit") == "joins" and joins_limit == "joins" and
              hour_pause.isdigit() and int(hour_pause) <= 3600 + 120 and counted == "1",
              "a session takes a bounded number of members in an hour, the attempts it refuses not counted")
        # The installations of one address take a share of that hour, and those of another address, reached here
        # as behind a trusted front, still join.
        override({"joins_per_session_hour": 5, "joins_per_address_hour": 2, "trust_forwarded_proto": True})
        sql("DELETE FROM tr_joins")
        near = [call(outsider, "POST", "sessions/%s/members" % sp, joining(secrets.token_hex(16)))[0]
                for _ in range(3)]
        far = from_other_address(outsider, "sessions/%s/members" % sp, {"X-Forwarded-Proto": "https"},
                                 method="POST", body=joining(secrets.token_hex(16)))[0]
        session_count = sql("SELECT SUM(count) FROM tr_joins WHERE session = '%s' AND source = ''" % sp)
        address_counts = sql("SELECT GROUP_CONCAT(count ORDER BY count) FROM tr_joins WHERE session = '%s' AND "
                             "source <> ''" % sp)
        check(near == [200, 200, 429] and far == 200 and session_count == "3" and address_counts == "1,2",
              "the installations of one address take their share of the members of an hour, and those of another "
              "address still join")
        override({"dsn": "mysql:unix_socket=%s;dbname=training" % os.path.join(WORK, "absent.sock")})
        status, j = call(space_member, "GET", "sessions/%s/space" % sp)
        paused = last_headers.get("Retry-After", "")
        check(status == 503 and j.get("error") == "busy" and paused.isdigit() and 5 <= int(paused) <= 30 and
              j.get("limit") == "database" and last_headers.get("X-Training-Limit") == "database",
              "a database out of reach answers busy, with the pause before a new attempt, and names the database")
        through = [call(space_member, "GET", "sessions/%s/poll?all=0" % sp)[1].get("error"),
                   call(space_owner, "POST", "sessions/%s/bans" % sp, {"keys": [secrets.token_hex(16)]})[1]
                   .get("error")]
        check(through == ["busy", "busy"], "the gate lets the routes poll and bans through to the base")
        # The gate refuses before the database what no program sends: with the base out of reach, each refusal says
        # what it is, never busy.
        override({"dsn": "mysql:unix_socket=%s;dbname=training" % os.path.join(WORK, "absent.sock"),
                  "max_chunk": 1000})
        refusals = [call(space_member, "GET", "nowhere/at/all")[1].get("error"),
                    call("not-a-token", "GET", "sessions")[1].get("error"),
                    call(space_member, "GET", "sessions/NOT-A-SESSION/space")[1].get("error"),
                    call(space_member, "POST", "sessions/%s/boxes/nobody" % sp, b"x", True)[1].get("error"),
                    call(space_member, "DELETE", "sessions/%s/objects/xyz" % sp)[1].get("error"),
                    call(space_member, "GET", "sessions/%s/objects/%s/chunks/99999999" % (sp, secrets.token_hex(16)))
                    [1].get("error"),
                    call(space_member, "PUT", "sessions/%s/objects/%s/chunks/0" % (sp, secrets.token_hex(16)),
                         b"x" * 2000, True)[1].get("error"),
                    call(None, "GET", "status", extra={"X-Training-Operator": "0" * 64})[1].get("error")]
        check(refusals == ["route", "token", "session", "box", "object", "chunk", "too_large", "route"],
              "the gate refuses a route, a token, a part and a body out of form before the database")
        gate = os.path.join(WORK, "store", "gate")
        # Requests a page of a browser sends, and refusals a program may draw (an installation the relay forgot),
        # count against no one: nobody sharing the address of a client closes it.
        override({"gate_failures_per_minute": 5, "gate_block_seconds": 30})
        fresh_minute()
        browsers = [call(space_member, "GET", "sessions", extra={"Origin": "https://example.com"})[1].get("error")
                    for _ in range(4)]
        browsers += [call(None, "GET", "sessions", extra={"Sec-Fetch-Mode": "no-cors", "Sec-Fetch-Dest": "image"})
                     [1].get("error") for _ in range(4)]
        forgotten = [call(secrets.token_hex(32), "GET", "sessions")[1].get("error") for _ in range(4)]
        still = call("bad", "GET", "sessions")[1].get("error")
        check(browsers == ["origin"] * 8 and forgotten == ["unknown"] * 4 and still == "token",
              "requests of a page of a browser and installations the relay forgot count against no one")
        for name in os.listdir(gate):
            if name.startswith("c."):
                os.remove(os.path.join(gate, name))
        # An address past its requests out of form in a minute has them refused for a while; its valid requests go
        # on, and another address is not touched.
        fresh_minute()
        bad = [call("bad", "GET", "sessions")[0] for _ in range(6)]
        status, j = call("bad", "GET", "sessions")
        paused = last_headers.get("Retry-After", "")
        valid = call(space_member, "GET", "sessions/%s/space" % sp)[0]
        other = from_other_address(space_member, "sessions/%s/space" % sp)
        check(bad == [401] * 6 and status == 429 and j.get("error") == "refused" and j.get("limit") == "form" and
              paused.isdigit() and
              1 <= int(paused) <= 30 and valid == 200 and other[0] == 403 and other[1].get("error") == "https",
              "an address past its requests out of form has them refused for a while, its valid requests going on")
        # The counters of the gate are files of its folder: removed, the address is free again.
        for name in os.listdir(gate):
            if name.startswith("c."):
                os.remove(os.path.join(gate, name))
        override({"gate_requests_per_minute": 5})
        fresh_minute()
        codes = [call(space_member, "GET", "sessions/%s/space" % sp)[0] for _ in range(7)]
        paused = last_headers.get("Retry-After", "")
        check(codes == [200] * 5 + [429] * 2 and paused.isdigit() and 1 <= int(paused) <= 70 and
              last_headers.get("X-Training-Limit") == "address",
              "the requests of one address in a minute are bounded, with the pause to the next minute")
        for name in os.listdir(gate):
            if name.startswith("c."):
                os.remove(os.path.join(gate, name))
        override({"gate_registrations_per_hour": 2})
        registered = [call(secrets.token_hex(32), "POST", "installations")[0] for _ in range(3)]
        check(registered == [200, 200, 429] and last_headers.get("X-Training-Limit") == "registration",
              "the registrations of one address in an hour are bounded")
        for name in os.listdir(gate):
            if name.startswith("c."):
                os.remove(os.path.join(gate, name))
        # A slot held by another request: none left for the address, the relay answers busy with a short pause.
        override({"gate_concurrent": 1})
        import fcntl
        with open(os.path.join(gate, "slot.0"), "a") as held:
            fcntl.flock(held, fcntl.LOCK_EX)
            status, j = call(space_member, "GET", "sessions/%s/space" % sp)
            paused = last_headers.get("Retry-After", "")
            fcntl.flock(held, fcntl.LOCK_UN)
        check(status == 503 and j.get("error") == "busy" and j.get("limit") == "address" and paused.isdigit() and
              2 <= int(paused) <= 10 and call(space_member, "GET", "sessions/%s/space" % sp)[0] == 200,
              "the requests that run at once are bounded: beyond, the relay is busy for a moment")
        # Saturation: a flood from one address, sent at once by sixteen clients, never reaches the base beyond the
        # bounds of the gate. Tokens out of form open no connection of the base, and the address is refused once
        # past its refusals of a minute; valid requests past the requests of a minute are refused before it.
        def connections():
            v = sql("SHOW GLOBAL STATUS LIKE 'Connections'")
            return int(v.split()[1]) if v else 0

        def flood(token, count, out):
            for _ in range(count):
                out.append(call(token, "GET", "sessions")[0])

        def run_flood(token, count):
            out = []
            workers = [threading.Thread(target=flood, args=(token, count, out)) for _ in range(16)]
            for w in workers:
                w.start()
            for w in workers:
                w.join()
            return out

        for name in os.listdir(gate):
            if name.startswith("c."):
                os.remove(os.path.join(gate, name))
        override({"gate_failures_per_minute": 60, "gate_block_seconds": 30})
        fresh_minute()
        before = connections()
        garbage = run_flood("x" * 64, 25)
        opened = connections() - before
        check(len(garbage) == 400 and 61 <= garbage.count(401) <= 70 and garbage.count(429) == 400 -
              garbage.count(401) and opened <= 1,
              "a flood of tokens out of form opens no connection of the base, and its address is refused past its "
              "bound (%d refusals, %d connections)" % (garbage.count(401), opened))
        for name in os.listdir(gate):
            if name.startswith("c."):
                os.remove(os.path.join(gate, name))
        override({"gate_requests_per_minute": 50})
        fresh_minute()
        before = connections()
        valid = run_flood(space_member, 10)
        opened = connections() - before
        check(len(valid) == 160 and valid.count(200) == 50 and valid.count(429) == 110 and opened <= 51,
              "a flood of valid requests reaches the base within the requests of a minute of its address alone "
              "(%d connections)" % opened)
        for name in os.listdir(gate):
            if name.startswith("c."):
                os.remove(os.path.join(gate, name))
        # A member leaves its master a bounded number of messages unread, and leaves more once its master read them.
        override({"master_box_per_member": 2})
        status, j = call(space_owner, "GET", "sessions/%s/boxes/master?after=0" % sp)
        last = max([m[0] for m in j.get("messages", [])] or [0])
        if last:
            call(space_owner, "DELETE", "sessions/%s/boxes/master?through=%d" % (sp, last))
        box_codes = [call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"m%d" % n, True)[0]
                     for n in range(3)]
        status, j = call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"m9", True)
        paused = last_headers.get("Retry-After", "")
        read = call(space_owner, "GET", "sessions/%s/boxes/master?after=0" % sp)[1]
        last = max([m[0] for m in read.get("messages", [])] or [0])
        call(space_owner, "DELETE", "sessions/%s/boxes/master?through=%d" % (sp, last))
        again = call(space_member, "POST", "sessions/%s/boxes/master" % sp, b"m10", True)[0]
        check(box_codes == [200, 200, 507] and status == 507 and j.get("error") == "master_box" and
              paused == "120" and again == 200,
              "a member leaves its master a bounded number of messages unread, more once its master read them")
    finally:
        override({})
    # The refusals for the rate counted in this minute go with it.
    time.sleep(61 - time.time() % 60)
# The objects of a member go to the owner and back to their uploader: members share nothing through them.
other_member = installation()
other_key = secrets.token_hex(16)
call(other_member, "POST", "sessions/%s/members" % sp, joining(other_key))
private = secrets.token_hex(16)
check(call(space_member, "PUT", "sessions/%s/objects/%s/chunks/0" % (sp, private), b"p" * 100, True)[0] == 200,
      "a member uploads an object for the owner")
status, j = call(other_member, "GET", "sessions/%s/objects/%s/chunks/0" % (sp, private))
check(status == 403 and j.get("error") == "object", "another member cannot read it")
check(call(space_owner, "GET", "sessions/%s/objects/%s/chunks/0" % (sp, private))[0] == 200 and
      call(space_member, "GET", "sessions/%s/objects/%s/chunks/0" % (sp, private))[0] == 403,
      "the owner reads it, and its uploader no more: a session is no drop")
check(call(other_member, "GET", "sessions/%s/objects/%s/chunks/0" % (sp, theirs))[0] == 200,
      "every member reads the objects of the owner")

# The relay answers the programs alone, in the types of its routes, and no answer is a page.
status, j = call(space_member, "GET", "sessions/%s/space" % sp, extra={"Origin": "https://example.com"})
check(status == 403 and j.get("error") == "origin", "a request of a page of a browser is refused")
check(call(space_member, "PATCH", "sessions/%s/space" % sp)[0] == 405, "a method the programs do not use is refused")
status, _ = call(space_member, "POST", "sessions/%s/boxes/master" % sp, {"text": "json"})
check(status == 415, "a message comes as sealed bytes")
req = urllib.request.Request(BASE + "index.php/sessions", data=b"kind=public", method="POST",
                             headers={"X-Training-Token": space_owner,
                                      "Content-Type": "application/x-www-form-urlencoded"})
try:
    urllib.request.urlopen(req)
    form = 200
except urllib.error.HTTPError as e:
    form = e.code
check(form == 415, "a form of a page is refused")
call(space_member, "GET", "sessions/%s/space" % sp)
csp = last_headers.get("Content-Security-Policy", "")
check("default-src 'none'" in csp and "sandbox" in csp and last_headers.get("X-Frame-Options") == "DENY" and
      last_headers.get("X-Content-Type-Options") == "nosniff", "no answer runs, loads or is framed")
call(space_owner, "GET", "sessions/%s/objects/%s/chunks/0" % (sp, private))
check(last_headers.get("Content-Disposition") == "attachment", "a chunk is a download")


def b64url(data):
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def grant_for(installation_id, sessions=4, relay="127.0.0.1", issued=None, expires=None, grant_id=None, key=None):
    issued = int(time.time()) if issued is None else issued
    payload = json.dumps({"version": 1, "relay": relay, "installation": installation_id,
                          "sessions": sessions, "issued": issued,
                          "expires": issued + 86400 if expires is None else expires,
                          "id": grant_id or secrets.token_hex(16), "name": "test"}).encode()
    signature = subprocess.run(["openssl", "dgst", "-sha256", "-sign", key or os.path.join(WORK, "authority.pem")],
                               input=payload, capture_output=True, check=True).stdout
    return b64url(payload) + "." + b64url(signature)


if WORK:
    try:
        override({"require_grant": True})
        owner_token = secrets.token_hex(32)
        status, j = call(owner_token, "POST", "installations")
        me = j["installation"]
        public = body()
        status, j = call(owner_token, "POST", "sessions", public)
        check(status == 403 and j.get("error") == "grant", "a session is created with a grant of the operator alone")
        stranger = os.path.join(WORK, "stranger.pem")
        subprocess.run(["openssl", "ecparam", "-name", "prime256v1", "-genkey", "-noout", "-out", stranger], check=True)
        refused = [
            grant_for(me, key=stranger),
            grant_for(me, relay="relay.example"),
            grant_for(secrets.token_hex(16)),
            grant_for(me, issued=int(time.time()) - 3 * 86400, expires=int(time.time()) - 86400),
            grant_for(me, issued=int(time.time()), expires=int(time.time()) + 500 * 86400),
            grant_for(me) + "x",
            "not.a-grant",
        ]
        codes = [call(owner_token, "POST", "sessions", dict(public, grant=g)) for g in refused]
        check(all(c[0] == 403 and c[1].get("error") == "grant" for c in codes),
              "a grant of another key, relay or installation, expired, too long or altered is refused")
        granted_id = secrets.token_hex(16)
        g = grant_for(me, sessions=2, grant_id=granted_id)
        status, j = call(owner_token, "POST", "sessions", dict(public, grant=g))
        check(status == 200, "a grant of the operator creates a session")
        first = j.get("session", "")
        status, j = call(owner_token, "POST", "sessions", dict(public, grant=g))
        second = j.get("session", "")
        check(status == 200 and call(owner_token, "POST", "sessions", dict(public, grant=g))[0] == 409,
              "a grant bounds the open sessions of its installation")
        tool = os.environ.get("TRAINING_GRANT_TOOL")
        if tool:
            call(owner_token, "DELETE", "sessions/%s" % second)
            issued = subprocess.run([tool, "issue", os.path.join(WORK, "authority.pem"), me, "127.0.0.1",
                                     "--days", "1", "--name", "test"],
                                    capture_output=True, check=True, text=True).stdout.strip()
            status, j = call(owner_token, "POST", "sessions", dict(public, grant=issued))
            check(status == 200, "a grant that albireo-training-grant issues creates a session")
            second = j.get("session", second)
        joiner = installation()
        call(joiner, "POST", "sessions/%s/members" % first, joining(secrets.token_hex(16)))
        # The revision of the directory follows its answer alone: a grant revoked elsewhere leaves it, one of a session
        # it lists changes it at once (0.10.0).
        call(joiner, "GET", "sessions?lookup=" + lookup)
        listed_tag = last_headers.get("ETag", "")
        override({"require_grant": True, "revoked_grants": [secrets.token_hex(16)]})
        elsewhere_revoked = call(joiner, "GET", "sessions?lookup=" + lookup, extra={"If-None-Match": listed_tag})[0]
        override({"require_grant": True, "revoked_grants": [granted_id]})
        listed = call(joiner, "GET", "sessions?lookup=" + lookup, extra={"If-None-Match": listed_tag})
        check(elsewhere_revoked == 304 and listed[0] == 200 and
              all(x["session"] != first for x in listed[1]["sessions"]),
              "the revision of the directory follows its answer alone, a grant revoked there changing it at once")
        status, j = call(joiner, "GET", "sessions/%s" % first)
        check(status == 200 and j["state"] == "closed" and
              call(joiner, "POST", "sessions/%s/boxes/master" % first, b"x", True)[0] == 410,
              "a grant revoked closes its session at its next request, whatever the route")
        check(all(x["session"] != first for x in call(joiner, "GET", "sessions?lookup=" + lookup)[1]["sessions"]),
              "and the directory shows it no more")
        check(call(owner_token, "POST", "sessions", dict(public, grant=g))[1].get("error") == "grant",
              "a grant revoked creates nothing more")
        override({"require_grant": True, "banned_installations": [me]})
        status, j = call(owner_token, "GET", "sessions?lookup=" + lookup)
        check(status == 403 and j.get("error") == "banned", "an installation banned is refused")
        if second:
            check(call(joiner, "GET", "sessions/%s/space" % second)[0] in (403, 410) and
                  call(joiner, "POST", "sessions/%s/members" % second, joining(secrets.token_hex(16)))[0] == 410,
                  "and its sessions close")
        operator = secrets.token_hex(32)
        override({"operator_token_hash": hashlib.sha256(operator.encode()).hexdigest()})
        status, j = call(None, "GET", "status", extra={"X-Training-Operator": operator})
        check(status == 200 and j.get("schema") == "8" and j.get("installations", 0) > 0 and "bytes" in j and
              "free_disk" in j, "the operator reads the counts of the relay with its token")
        check(call(None, "GET", "status", extra={"X-Training-Operator": secrets.token_hex(32)})[0] == 401,
              "another token reads nothing")
        installations = j.get("installations", 0)
        # A relay whose operator names its masters creates the sessions of their infrastructures alone, under the
        # lookup and the key of admission that the identity of one of them derives, and says how many it names;
        # a setting out of its form stops the relay.
        fingerprint = secrets.token_hex(32)
        bound_lookup, bound_join = infrastructure(fingerprint)
        operator_hash = hashlib.sha256(operator.encode()).hexdigest()
        bound_owner = installation()
        override({"operator_token_hash": operator_hash, "masters": [fingerprint]})
        named = call(None, "GET", "status", extra={"X-Training-Operator": operator})[1].get("masters")
        foreign = call(bound_owner, "POST", "sessions", body())
        mixed = call(bound_owner, "POST", "sessions", {"lookup": bound_lookup, "join": join_hash,
                                                       "description": "eA=="})
        status, j = call(bound_owner, "POST", "sessions", {"lookup": bound_lookup, "join": bound_join,
                                                           "description": "eA=="})
        served = j.get("session", "")
        override({"operator_token_hash": operator_hash, "masters": [fingerprint.upper()]})
        broken = call(bound_owner, "GET", "sessions")
        override({"operator_token_hash": operator_hash})
        if served:
            call(bound_owner, "DELETE", "sessions/%s" % served)
        check(named == 1 and foreign[0] == 403 and foreign[1].get("error") == "infrastructure" and
              mixed[0] == 403 and mixed[1].get("error") == "infrastructure" and status == 200 and
              len(served) == 32 and broken[0] == 500 and broken[1].get("error") == "configuration",
              "a relay bound to its masters creates the sessions of their infrastructures alone")
        # The installation of that check counts among those the relay holds.
        installations = call(None, "GET", "status", extra={"X-Training-Operator": operator})[1].get("installations", 0)
        # Installations of earlier tests on the same relay could make room once an hour old: none does here.
        override({"max_installations": installations, "evictable_after_seconds": 1 << 40})
        # The relay counts its installations once a minute between registrations: the test lifts that count.
        sql("DELETE FROM tr_meta WHERE name = 'installations'")
        status, j = call(secrets.token_hex(32), "POST", "installations")
        check(status == 507 and j.get("error") == "installations" and
              call(space_owner, "POST", "installations")[0] == 200,
              "the relay holds a bounded number of installations, the ones it holds registering again")
        lone = secrets.token_hex(32)
        override({"max_installations": installations + 1, "evictable_after_seconds": 1 << 40})
        sql("DELETE FROM tr_meta WHERE name = 'installations'")
        status, j = call(lone, "POST", "installations")
        token_hash = hashlib.sha256(lone.encode()).hexdigest()
        check(status == 200 and j.get("installation") == hashlib.sha256(("installation|" + token_hash).encode())
              .hexdigest()[:32], "the identifier of an installation comes from its token, which it gives again "
              "after the relay forgot it")
        check(call(secrets.token_hex(32), "POST", "installations")[0] == 507,
              "at the bound, the installations seen lately make no room")
        time.sleep(2)
        override({"max_installations": installations + 1, "evictable_after_seconds": 1})
        # The relay keeps for a minute that nothing could make room: the test lifts that mark.
        sql("DELETE FROM tr_meta WHERE name = 'installations_full'")
        check(call(secrets.token_hex(32), "POST", "installations")[0] == 200,
              "at the bound, the installation unseen the longest among those that hold nothing makes room")
        override({})
        # The installation pushed out registers again under its identifier, as a client does on 401 unknown.
        again = True
        for t in (outsider, lone):
            if call(t, "GET", "sessions")[0] == 401:
                again = again and call(t, "POST", "installations")[1].get("installation") == derived(t)
        check(again, "an installation pushed out registers again under the identifier of its token")
        check(call(None, "GET", "status", extra={"X-Training-Operator": operator})[0] == 404,
              "without the hash of a token the route does not exist")
        # From another address than the loopback, HTTPS alone, and X-Forwarded-Proto only from a trusted front.
        forged = {"X-Forwarded-Proto": "https"}
        check(from_other_address(outsider, "sessions")[0] == 403 and
              from_other_address(outsider, "sessions", forged)[0] == 403,
              "plain HTTP is refused from another address, a forged X-Forwarded-Proto too")
        override({"trust_forwarded_proto": True})
        check(from_other_address(outsider, "sessions", forged)[0] == 200,
              "behind a trusted front, X-Forwarded-Proto gives the scheme")
        override({})
        if sql("SELECT 1") == "1":
            # The forgetting: an installation a day old that never came back is forgotten by the cleanup.
            idle = installation()
            sql("UPDATE tr_installations SET created = created - 90000, last_seen = created WHERE id = '%s'"
                % derived(idle))
            sql("UPDATE tr_meta SET value = '0' WHERE name = 'forget_installations'")
            forgotten = False
            for _ in range(400):
                call(outsider, "GET", "sessions")
                if sql("SELECT COUNT(*) FROM tr_installations WHERE id = '%s'" % derived(idle)) == "0":
                    forgotten = True
                    break
            refused = call(idle, "GET", "sessions")[0]
            status, j = call(idle, "POST", "installations")
            check(forgotten and refused == 401 and j.get("installation") == derived(idle) and
                  call(idle, "GET", "sessions")[0] == 200,
                  "the cleanup forgets an installation that never came back, which registers again as itself")
            # A member that left holds nothing: at the bound, it makes room like any idle installation, and its
            # keys stay counted against its identifier.
            left = installation()
            left_key = secrets.token_hex(16)
            call(left, "POST", "sessions/%s/members" % sp, joining(left_key))
            call(left, "DELETE", "sessions/%s/members/%s" % (sp, left_key))
            sql("UPDATE tr_installations SET last_seen = 1 WHERE id = '%s'" % derived(left))
            count = int(sql("SELECT COUNT(*) FROM tr_installations"))
            override({"max_installations": count, "evictable_after_seconds": 1})
            sql("DELETE FROM tr_meta WHERE name = 'installations_full'")
            status = call(secrets.token_hex(32), "POST", "installations")[0]
            gone = sql("SELECT COUNT(*) FROM tr_installations WHERE id = '%s'" % derived(left)) == "0"
            override({})
            check(status == 200 and gone and call(left, "POST", "installations")[1].get("installation") ==
                  derived(left) and sql("SELECT keys_used FROM tr_usage WHERE session = '%s' AND installation = '%s'"
                                        % (sp, derived(left))) == "1",
                  "a member that left makes room at the bound, its keys still counted when it returns")
            # A base of schema 5, without the indexes of the forgetting, the counts of schema 7 nor the members
            # heard of schema 8, comes to schema 8 at the next request, its members heard.
            sql("ALTER TABLE tr_installations DROP INDEX tr_installations_seen; "
                "ALTER TABLE tr_members DROP INDEX tr_members_by_installation; "
                "ALTER TABLE tr_members DROP COLUMN heard; "
                "DROP TABLE tr_transfer; DROP TABLE tr_joins; "
                "UPDATE tr_meta SET value = '5' WHERE name = 'schema'")
            call(outsider, "GET", "sessions")
            check(sql("SELECT value FROM tr_meta WHERE name = 'schema'") == "8" and
                  sql("SELECT COUNT(DISTINCT INDEX_NAME) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA = "
                      "'training' AND INDEX_NAME IN ('tr_installations_seen', 'tr_members_by_installation')") == "2" and
                  sql("SELECT COUNT(*) FROM information_schema.TABLES WHERE TABLE_SCHEMA = 'training' AND "
                      "TABLE_NAME IN ('tr_transfer', 'tr_joins')") == "2" and
                  sql("SELECT COUNT(*) FROM tr_members WHERE heard = 0") == "0" and
                  sql("SELECT COLUMN_DEFAULT FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = 'training' AND "
                      "TABLE_NAME = 'tr_members' AND COLUMN_NAME = 'heard'") in ("0", "'0'"),
                  "a base of schema 5 gets the indexes of schema 6, the counts of schema 7 and the members heard of "
                  "schema 8 at the next request")
    finally:
        override({})
call(space_owner, "DELETE", "sessions/%s" % sp)

# Binary streams where the relay reads text (0.19.0): bytes outside UTF-8, NUL and control characters in the members of
# its JSON bodies, bodies of random bytes, the escape of a NUL or of a byte above 0x7f in its paths and queries, arrays
# where a query names a value, and bytes outside the printable ASCII in its token. Each request gets an answer of the
# 4xx family in JSON, a path with an escape the answer of no route, and none reaches a failure of PHP (500) nor writes
# to the log of PHP.
def raw(method, route, body=b"", headers=None):
    import socket
    from urllib.parse import urlparse
    u = urlparse(BASE)
    # The request as it is written, in HTTP/1.0 over a plain connection, as the relay of serve.sh takes it: an answer
    # without chunks, which this reader does not join.
    head = [b"%s %sindex.php/%s HTTP/1.0" % (method.encode(), u.path.encode(), route),
            b"Host: " + u.netloc.encode(), b"User-Agent: test-relay", b"Connection: close",
            b"Content-Length: %d" % len(body)]
    for k, v in (headers or {}).items():
        head.append(k + b": " + v)
    with socket.create_connection((u.hostname, u.port or 80), timeout=30) as c:
        c.sendall(b"\r\n".join(head) + b"\r\n\r\n" + body)
        data = b""
        while True:
            part = c.recv(65536)
            if not part:
                break
            data += part
    status = int(data.split(b" ", 2)[1]) if data.startswith(b"HTTP/") else 0
    payload = data.split(b"\r\n\r\n", 1)[1] if b"\r\n\r\n" in data else b""
    try:
        answer = json.loads(payload or b"{}")
    except ValueError:
        answer = None
    return status, answer


php_log = os.path.join(WORK, "php.log") if WORK else None
log_before = os.path.getsize(php_log) if php_log and os.path.exists(php_log) else 0
JSON = {b"Content-Type": b"application/json"}
binary_cases = []


def binary_case(what, status, answer, error=None):
    binary_cases.append((what, status, answer, error))


tok = master.encode()
# The grant, which this relay does not ask for, is left aside: a member that a relay does not read is not refused.
fields = {"lookup": lookup, "join": join_hash, "description": "eA==", "id": "0" * 32}
for name in fields:
    for bad in ("\u0000", "\u001b[2J", "a\u0000b", "\u0007\u0008"):
        b = dict(fields)
        b[name] = fields[name][:4] + bad
        st, ans = raw("POST", b"sessions", json.dumps(b).encode(), {**JSON, b"X-Training-Token": tok})
        binary_case("POST sessions, %s holding %r" % (name, bad), st, ans)
for raw_body in (b'{"lookup": "\xff\xfe\xfd", "join": "x"}', b'{"description": "\xc0\x80"}',
                 b'{"lookup": "\xed\xa0\x80"}', os.urandom(512), b"\x00" * 64, b"\x1f\x8b\x08\x00" + os.urandom(64)):
    for route in (b"sessions", b"sessions/%s/members" % s.encode(), b"sessions/%s/objects" % s.encode(),
                  b"sessions/%s/bans" % s.encode()):
        st, ans = raw("POST", route, raw_body, {**JSON, b"X-Training-Token": tok})
        binary_case("POST %s with a body of %d bytes not JSON in UTF-8" % (route.decode(), len(raw_body)), st, ans)
for name, value in (("key_id", "\u0000" * 32), ("join_key", JOIN[:8] + "\u001b"), ("keys", ["\u0000"]),
                    ("drop", ["\u00ff" * 32]), ("keys", [{"a": 1}]), ("drop", "\u0000")):
    route = {"key_id": b"members", "join_key": b"members", "keys": b"bans", "drop": b"objects"}[name]
    b = joining(key) if route == b"members" else {}
    b[name] = value
    st, ans = raw("POST", b"sessions/%s/%s" % (s.encode(), route), json.dumps(b).encode(),
                  {**JSON, b"X-Training-Token": student.encode()})
    binary_case("POST sessions/*/%s, %s holding %r" % (route.decode(), name, value), st, ans)
for path in (b"sessions/%00", b"sessions/" + b"%ff" * 32, b"sessions/%s%%00" % s.encode(),
             b"sessions/%s/boxes/%%00all" % s.encode(),
             b"sessions/%s/objects/%s/chunks/%%00" % (s.encode(), b"0" * 32),
             b"sessions/%s/boxes/all?after=%%00" % s.encode(), b"sessions/%s/boxes/all?after[]=1" % s.encode(),
             b"sessions/%s/poll?key[]=1&own=0" % s.encode(), b"sessions/%s/poll?key=%s&own=%%ff" % (s.encode(),
             key.encode()), b"sessions/%s/poll?space[]=1" % s.encode(), b"sessions?lookup[]=1",
             b"sessions?lookup=%00" + b"0" * 31):
    st, ans = raw("GET", path, b"", {b"X-Training-Token": student.encode()})
    binary_case("GET %s" % path.decode(), st, ans, "route" if b"%" in path.split(b"?")[0] else None)
st, ans = raw("DELETE", b"sessions/%s/boxes/all?through[]=1" % s.encode(), b"", {b"X-Training-Token": tok})
binary_case("DELETE a box through an array", st, ans)
for token in (b"\x00" * 64, b"\xff" * 64, b"\x1b[2J" + b"0" * 60, master.encode()[:63] + b"\x00"):
    st, ans = raw("GET", b"sessions/%s" % s.encode(), b"", {b"X-Training-Token": token})
    binary_case("a token of bytes %r" % token[:6], st, ans)
st, ans = raw("PUT", b"sessions/%s/objects/%s/chunks/0" % (s.encode(), b"f" * 32), os.urandom(256),
              {b"X-Training-Token": student.encode(), b"Content-Type": b"application/json"})
binary_case("a chunk sent as JSON", st, ans)
failed = [(w, st) for w, st, ans, error in binary_cases
          if not (400 <= st < 500 and isinstance(ans, dict) and ans.get("error")
                  and (error is None or ans.get("error") == error))]
check(not failed, "binary streams in bodies, paths, queries and tokens get an answer of the 4xx family in JSON (%d "
      "requests%s)" % (len(binary_cases), "" if not failed else "; " + "; ".join("%s: %d" % f for f in failed[:4])))
if php_log:
    with open(php_log, "rb") as f:
        f.seek(log_before)
        written = [line for line in f.read().split(b"\n") if b"PHP " in line or b"training relay:" in line]
    check(not written, "and none of them writes to the log of PHP (%s)" % (written[:2] if written else "nothing"))


check(call(student, "DELETE", "sessions/%s" % s)[0] == 403, "a member cannot close the session")
check(call(master, "DELETE", "sessions/%s" % s)[0] == 200, "the owner closes it")
check(call(master, "POST", "sessions/%s/boxes/all" % s, b"late", True)[0] == 410, "a closed session takes nothing")
status, j = call(student, "GET", "sessions/%s/boxes/all?after=0" % s)
check(status == 200 and [base64.b64decode(m[1]) for m in j["messages"]] == [b"broadcast"],
      "its messages stay readable for its members until their retention")
status, j = call(student, "GET", "sessions/%s/poll?key=%s&own=0&all=0" % (s, key))
check(status == 200 and j.get("state") == "closed" and
      [base64.b64decode(m[1]) for m in j["boxes"][1]["messages"]] == [b"broadcast"],
      "a poll reads them too, and says the session is closed")
status, j = call(outsider, "GET", "sessions/%s" % s)
check(status == 200 and j["state"] == "closed", "and stays as a tombstone")
print("%s: %d failure(s)" % ("FAILED" if failures else "PASSED", failures))
sys.exit(1 if failures else 0)
