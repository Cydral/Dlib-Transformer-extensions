#!/bin/bash
# Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
# License: Boost Software License   See LICENSE.txt for the full license.
#
# Serves the relay on http://127.0.0.1:8099/api/training/v1/ (PORT changes the port) from a private
# MariaDB server and the server built into PHP, in a scratch folder, for the tests:
#     relay/tests/serve.sh start <scratch folder>
#     python3 relay/tests/test_relay.py http://127.0.0.1:8099/api/training/v1/ <scratch folder>
#     build-training/bin/test_relay_round http://127.0.0.1:8099/api/training/v1/
#     relay/tests/serve.sh check <scratch folder>
#     relay/tests/serve.sh stop <scratch folder>
# The relay of the tests holds the public key of an operator made for it (authority.pem and authority.pub of
# the scratch folder, by openssl) under the name 127.0.0.1, and creates sessions without grant unless a test
# asks for them (require_grant in overrides.json). Its gate counts no request, refusal or registration of an
# address, the tests all coming from the loopback, unless a test asks for it; it keeps its slots.
# check compares the counters of the relay (sessions, members, totals, rows of the database) with the rows
# they count. The server of PHP runs four workers, PHP_CLI_SERVER_WORKERS workers when it is set, so that
# requests run at once.
# Needs mariadb-server and php with pdo_mysql (apt install mariadb-server php-cli php-mysql). MYSQL_BASE names a
# folder where the packages mysql-server-core-8.0 and mysql-client-core-8.0 of Ubuntu and the libraries they need
# (libaio1t64, libevent-core-2.1-7t64, libevent-pthreads-2.1-7t64, libprotobuf-lite32t64) are extracted
# (apt-get download, then dpkg -x <package> <folder>): the relay then runs over MySQL 8.0 (8.4 refuses the
# mysql_native_password of its root), as on the shared offers of OVHcloud, and the clients of MariaDB of the tests
# reach it as root. The scratch folder and the socket of the server are kept to the account that runs the tests.
set -e
action=${1:-start}
work=$(realpath -m "${2:-/tmp/albireo-training-relay}")
port=${PORT:-8099}
here=$(cd "$(dirname "$0")/.." && pwd)
case "$action" in
start)
    # A folder that holds something else is never taken: stop removes what start made, and only there.
    if [ -d "$work" ] && [ -n "$(ls -A "$work")" ] && [ ! -f "$work/.albireo-training-relay-tests" ]; then
        echo "$work holds other files: give an empty or new folder" >&2
        exit 1
    fi
    umask 077
    mkdir -p "$work/store"
    touch "$work/.albireo-training-relay-tests"
    if [ -n "${MYSQL_BASE:-}" ]; then
        my() { LD_LIBRARY_PATH="$MYSQL_BASE/usr/lib/x86_64-linux-gnu" "$@"; }
        mkdir -p "$work/files"
        if [ ! -d "$work/db" ]; then
            my "$MYSQL_BASE/usr/sbin/mysqld" --no-defaults --initialize-insecure --basedir="$MYSQL_BASE/usr" \
                --lc-messages-dir="$MYSQL_BASE/usr/share/mysql" --datadir="$work/db" --user="$(id -un)" \
                > "$work/install.log" 2>&1
        fi
        # The files the server may read or write stay in an empty folder of the scratch folder.
        my "$MYSQL_BASE/usr/sbin/mysqld" --no-defaults --basedir="$MYSQL_BASE/usr" \
            --lc-messages-dir="$MYSQL_BASE/usr/share/mysql" --datadir="$work/db" --socket="$work/mysql.sock" \
            --secure-file-priv="$work/files" --skip-networking --mysqlx=OFF --user="$(id -un)" \
            --pid-file="$work/mysql.pid" > "$work/mysql.log" 2>&1 &
        for i in $(seq 1 60); do [ -S "$work/mysql.sock" ] && break; sleep 1; done
        my "$MYSQL_BASE/usr/bin/mysql" --no-defaults -S "$work/mysql.sock" -uroot \
            -e "ALTER USER 'root'@'localhost' IDENTIFIED WITH mysql_native_password BY ''"
    else
        if [ ! -d "$work/db" ]; then
            mariadb-install-db --no-defaults --datadir="$work/db" --auth-root-authentication-method=normal \
                --user="$(id -un)" > "$work/install.log" 2>&1
        fi
        mariadbd --no-defaults --datadir="$work/db" --socket="$work/mysql.sock" --skip-networking \
            --user="$(id -un)" --pid-file="$work/mysql.pid" > "$work/mariadb.log" 2>&1 &
        for i in $(seq 1 30); do [ -S "$work/mysql.sock" ] && break; sleep 1; done
    fi
    # The password of the account of the tests is drawn for each scratch folder, and kept in it alone.
    if [ ! -f "$work/db.password" ]; then
        (umask 077 && openssl rand -hex 16 > "$work/db.password")
    fi
    pass=$(cat "$work/db.password")
    mariadb --no-defaults -S "$work/mysql.sock" -uroot -e "CREATE DATABASE IF NOT EXISTS training;
        CREATE USER IF NOT EXISTS 'training'@'localhost' IDENTIFIED BY '$pass';
        ALTER USER 'training'@'localhost' IDENTIFIED BY '$pass';
        GRANT ALL ON training.* TO 'training'@'localhost'; FLUSH PRIVILEGES;"
    if [ ! -f "$work/authority.pem" ]; then
        (umask 077 && openssl ecparam -name prime256v1 -genkey -noout -out "$work/authority.pem")
        openssl ec -in "$work/authority.pem" -pubout -out "$work/authority.pub" 2> /dev/null
    fi
    # overrides.json of the scratch folder, read at each request, changes a setting for a test. The settings hold
    # the password of the base: the account that runs the tests alone reads them.
    umask 077
    cat > "$work/config.php" << CONF
<?php
\$overrides = '$work/overrides.json';
return array_merge(['dsn' => 'mysql:unix_socket=$work/mysql.sock;dbname=training;charset=utf8mb4',
        'user' => 'training', 'password' => '$pass', 'storage' => '$work/store',
        'rate_per_minute' => 100000, 'owner_rate_per_minute' => 100000, 'registrations_per_minute' => 1000,
        'registrations_per_address' => 1000, 'max_member_bytes' => 64 << 20, 'max_session' => 150 << 20,
        'max_member_db_bytes' => 64 << 20, 'max_session_unheard_db_bytes' => 1 << 30,
        'max_installation_db_bytes' => 1 << 30,
        'min_free_disk' => 0,
        'gate_requests_per_minute' => 0, 'gate_failures_per_minute' => 0, 'gate_registrations_per_hour' => 0,
        'require_grant' => false, 'relay_name' => '127.0.0.1', 'loopback_without_https' => true,
        'authority_keys' => [(string)file_get_contents('$work/authority.pub')]],
    is_file(\$overrides) ? (json_decode((string)file_get_contents(\$overrides), true) ?: []) : []);
CONF
    rm -f "$work/overrides.json"
    PHP_CLI_SERVER_WORKERS=${PHP_CLI_SERVER_WORKERS:-4} TRAINING_RELAY_CONFIG="$work/config.php" \
        php -S 127.0.0.1:$port -t "$here" > "$work/php.log" 2>&1 &
    echo $! > "$work/php.pid"
    sleep 1
    echo "relay on http://127.0.0.1:$port/api/training/v1/"
    ;;
check)
    differ=$(mariadb --no-defaults -S "$work/mysql.sock" -uroot -N training -e "SELECT
        (SELECT COUNT(*) FROM tr_sessions s
            LEFT JOIN (SELECT session, SUM(bytes) b FROM tr_usage GROUP BY session) u ON u.session = s.id
            WHERE s.bytes <> COALESCE(u.b, 0))
        + (SELECT COUNT(*) FROM tr_sessions s WHERE s.bytes <> LENGTH(s.description)
            + (SELECT COALESCE(SUM(m.bytes), 0) FROM tr_messages m WHERE m.session = s.id)
            + (SELECT COALESCE(SUM(o.bytes), 0) FROM tr_objects o WHERE o.session = s.id))
        + (SELECT COUNT(*) FROM (SELECT COALESCE(SUM(value), 0) v FROM tr_totals
                WHERE name = 'bytes' OR name LIKE 'bytes.%') t
            WHERE t.v <> (SELECT COALESCE(SUM(bytes), 0) FROM tr_sessions))
        + (SELECT COUNT(*) FROM tr_usage u WHERE u.bytes <>
            (SELECT COALESCE(SUM(m.bytes), 0) FROM tr_messages m
                WHERE m.session = u.session AND m.sender = u.installation)
            + (SELECT COALESCE(SUM(o.bytes), 0) FROM tr_objects o
                WHERE o.session = u.session AND o.uploader = u.installation)
            + (SELECT COALESCE(SUM(LENGTH(s.description)), 0) FROM tr_sessions s
                WHERE s.id = u.session AND s.owner = u.installation))
        + (SELECT COUNT(*) FROM tr_usage u WHERE u.db_bytes <>
            (SELECT COALESCE(SUM(m.bytes), 0) FROM tr_messages m
                WHERE m.session = u.session AND m.sender = u.installation)
            + (SELECT COALESCE(SUM(LENGTH(s.description)), 0) FROM tr_sessions s
                WHERE s.id = u.session AND s.owner = u.installation))
        + (SELECT COUNT(*) FROM (SELECT COALESCE(SUM(value), 0) v FROM tr_totals
                WHERE name = 'db' OR name LIKE 'db.%') t
            WHERE t.v <> (SELECT COALESCE(SUM(db_bytes), 0) FROM tr_usage))")
    if [ "$differ" != "0" ]; then
        echo "FAIL $differ counters of the relay differ from the rows they count"
        exit 1
    fi
    echo "ok   the counters of the relay agree with the rows they count"
    ;;
stop)
    if [ ! -f "$work/.albireo-training-relay-tests" ]; then
        echo "$work is no folder of serve.sh: nothing removed" >&2
        exit 0
    fi
    [ -f "$work/php.pid" ] && kill "$(cat "$work/php.pid")" 2> /dev/null || true
    [ -f "$work/mysql.pid" ] && kill "$(cat "$work/mysql.pid")" 2> /dev/null || true
    sleep 2
    rm -rf "$work"
    ;;
esac
