<?php
// Copyright (C) 2026 Cydral Technology (cydraltechnology@gmail.com)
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
    // The masters read and drop the objects of their whole cohort.
    'owner_rate_per_minute' => 1200,
    // A shared base of the Startup offer of OVHcloud holds 1 GB; the owner of a session keeps a margin.
    'max_database_bytes' => 800 << 20,
    // The storage folder shares the disk of the website.
    'min_free_disk' => 2 << 30,
    // The bytes of chunks an installation writes and reads in a day of UTC, the owner of an open session
    // taking the second bound, the members a session takes in an hour, and those it takes in an hour from the
    // installations of one address of client; 0 sets no bound.
    'daily_transfer_bytes' => 32000000000,
    'daily_owner_transfer_bytes' => 400000000000,
    'joins_per_session_hour' => 600,
    'joins_per_address_hour' => 100,
];
