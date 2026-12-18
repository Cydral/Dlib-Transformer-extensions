<?php
// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
//
// A model of private/training-relay.php, written once by the operator outside the root of the website
// (beside www/, mode 0600), which no chain of publication writes or reads; relay/tools/make_settings.py
// writes it from the values of the operator. It holds the only secret of the relay, the password of its
// database: a database of its own, which no other site of the hosting uses, under a password of its own
// of 24 characters or more drawn at random.
return [
    // The database. On a shared hosting of OVHcloud, the databases of the offer answer the servers of
    // the hosting alone, and their account holds every right on its base: the relay creates its tables
    // at its first request. An account restricted to reading and writing rows (Web Cloud Databases)
    // runs with 'migrate' => false, the operator migrating from the command line with
    //     php relay.php migrate <this file> [<a second file of the same form>]
    // where the second file, kept by the operator off the website, returns the user and password of an
    // account that may change the tables, which stand in for those of this file.
    'dsn' => 'mysql:host=localhost;dbname=training;charset=utf8mb4',
    'user' => 'training',
    'password' => 'change me',
    'migrate' => true,
    // Outside the root of the website, mode 0700: the folder training-store beside private/.
    'storage' => __DIR__ . '/../training-store',

    // The operator. A session is created with a grant it signs for the installation of the master
    // (albireo-training-grant issue), named for this relay; its public keys check the grants, several
    // during a change of key. A grant revoked, or an installation banned, closes its sessions.
    'require_grant' => true,
    'relay_name' => 'cydral-technology.eu',
    'authority_keys' => [
        // "-----BEGIN PUBLIC KEY-----\n...\n-----END PUBLIC KEY-----\n",
    ],
    'revoked_grants' => [],
    'banned_installations' => [],
    // The fingerprints (64 hexadecimal digits) of the identities of the masters whose infrastructures the relay
    // serves, which the page Settings of the window of a master shows: a session is then created under the lookup
    // and the key of admission that one of them derives alone, whatever grant it carries. Empty: every
    // infrastructure whose master holds a grant. After an act of succession, the fingerprint of the successor
    // joins the list before its first session.
    'masters' => [],
    // SHA-256 (hexadecimal) of the token that GET status asks for in X-Training-Operator; '' for none.
    'operator_token_hash' => '',

    // The transport. HTTPS alone; the scheme comes from HTTPS as the server gives it to PHP. A front that
    // ends TLS without setting HTTPS for PHP needs 'trust_forwarded_proto' => true, which takes the scheme
    // from X-Forwarded-Proto: a client sets that header at will where no such front stands.
    'require_https' => true,
    'trust_forwarded_proto' => false,
    // The loopback without HTTPS serves the relay of the tests alone (relay/tests/serve.sh).
    'loopback_without_https' => false,

    // The installations, known by an identifier derived from their token: an installation that owns no
    // session, takes part in none and stores no byte is forgotten after its silence, or after a
    // registration it never used, and registers again under the same identifier, the keys it used still
    // counted; at the bound, the one seen least recently among them makes room for a new one once unseen
    // for evictable_after_seconds, and a bound that nothing could lift is not walked again for a minute.
    'max_installations' => 100000,
    'idle_installation_days' => 60,
    'unused_installation_hours' => 24,
    'evictable_after_seconds' => 3600,

    // The bounds.
    'rate_per_minute' => 240,
    'max_session' => 4000000000,
    'max_member_bytes' => 1 << 30,
    'max_installation_bytes' => 8000000000,
    'max_relay' => 40000000000,
    // The masters read and drop the objects of their whole cohort; each key a batch of removals names counts as
    // one request, a batch taking half a minute of rate at most.
    'owner_rate_per_minute' => 1200,
    // A shared base of the Startup offer of OVHcloud holds 1 GB; the owner of a session keeps a margin.
    'max_database_bytes' => 800 << 20,
    // The messages the members a master has not answered keep together in the rows of its session, and those an
    // installation keeps there over the sessions it is a member of (0.12.0).
    'max_session_unheard_db_bytes' => 16 << 20,
    'max_installation_db_bytes' => 16 << 20,
    // The storage folder shares the disk of the website.
    'min_free_disk' => 2 << 30,
    // The bytes of chunks an installation writes and reads in a day of UTC, the owner of an open session
    // taking the second bound, the members a session takes in an hour, and those it takes in an hour from the
    // installations of one address of client; 0 sets no bound.
    'daily_transfer_bytes' => 32000000000,
    'daily_owner_transfer_bytes' => 400000000000,
    'joins_per_session_hour' => 600,
    'joins_per_address_hour' => 100,
    // The messages of one member that wait in the box of its master, unread; 0 sets no bound.
    'master_box_per_member' => 64,

    // The gate, which every request passes before the database, with its counters in the folder gate/ of the
    // storage folder under a hash of the address of the client salted for the day: the requests of one address
    // in a minute; its requests out of form in a minute (a route, a token or a body that no program of
    // Albireo-Training sends), beyond which its requests out of form are refused for gate_block_seconds, its
    // other requests going on; its registrations in an hour; the requests that run at once, of all the addresses
    // (kept under the connections of the base: 30 on the shared offers of OVHcloud) and of each one. A request of
    // a page of a browser, an installation the relay forgot or banned count against no address. The addresses of
    // a network behind one router count as one: a school or a company whose computers all take part may need more
    // requests in a minute. REMOTE_ADDR must name the client: a front server of the hosting that ends TLS gives
    // PHP the address of the client, as the shared offers of OVHcloud do, or every client counts as one address.
    // 0 sets no bound; 'gate' => false turns the gate off.
    'gate' => true,
    'gate_requests_per_minute' => 6000,
    'gate_failures_per_minute' => 60,
    'gate_block_seconds' => 600,
    'gate_registrations_per_hour' => 60,
    'gate_concurrent' => 24,
    'gate_concurrent_per_address' => 8,
];
