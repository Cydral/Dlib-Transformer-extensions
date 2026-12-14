-- Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
-- License: Boost Software License   See LICENSE.txt for the full license.
--
-- The tables of the relay of Albireo-Training (api/training/v1), version 8 of its schema. No table
-- holds an address, an e-mail or a name: installations are identifiers derived from the hash of
-- their token, by which they are known, sessions and objects random identifiers, messages and
-- chunks opaque bytes sealed end to end. The relay creates these tables itself at its first
-- request, and brings the tables of versions 1 to 7 to version 8; this file documents them.

CREATE TABLE IF NOT EXISTS tr_installations (
    id CHAR(32) NOT NULL PRIMARY KEY,       -- derived from the hash of its token
    token_hash CHAR(64) NOT NULL UNIQUE,
    created BIGINT NOT NULL,
    last_seen BIGINT NOT NULL,
    INDEX tr_installations_seen (last_seen)
);

CREATE TABLE IF NOT EXISTS tr_sessions (
    id CHAR(32) NOT NULL PRIMARY KEY,
    owner CHAR(32) NOT NULL,
    kind VARCHAR(16) NOT NULL,              -- session (public or organization before the infrastructures)
    lookup CHAR(32) NULL,                   -- the lookup identifier of its infrastructure
    join_hash CHAR(64) NULL,                -- the hash of the key of its infrastructure, none admitting nobody
    description MEDIUMBLOB NOT NULL,        -- signed by the identity of its master
    state VARCHAR(8) NOT NULL,              -- open or closed
    created BIGINT NOT NULL,
    closed BIGINT NULL,
    bytes BIGINT NOT NULL DEFAULT 0,        -- what the session stores, counted against its quota
    next_position BIGINT NOT NULL DEFAULT 0,
    grant_id CHAR(32) NULL,                 -- the grant of the operator it was created with
    INDEX tr_sessions_lookup (lookup),
    INDEX tr_sessions_kind (kind, state),
    INDEX tr_sessions_owner (owner, state)
);

CREATE TABLE IF NOT EXISTS tr_members (
    session CHAR(32) NOT NULL,
    key_id CHAR(32) NOT NULL,               -- the identifier of the key of a subscription
    installation CHAR(32) NOT NULL,
    created BIGINT NOT NULL,
    wrote TINYINT NOT NULL DEFAULT 0,       -- whether its installation wrote to the master since
    heard TINYINT NOT NULL DEFAULT 0,       -- whether the owner wrote to its box since: it stores objects
    PRIMARY KEY (session, key_id),
    INDEX tr_members_installation (session, installation),
    INDEX tr_members_by_installation (installation),
    INDEX tr_members_grace (wrote, created)
);

CREATE TABLE IF NOT EXISTS tr_bans (
    session CHAR(32) NOT NULL,
    key_id CHAR(32) NOT NULL,               -- a key the owner removed, which joins no more
    installation CHAR(32) NOT NULL DEFAULT '',   -- the installation that held it, which reads its own box
    created BIGINT NOT NULL,
    PRIMARY KEY (session, key_id)
);

CREATE TABLE IF NOT EXISTS tr_messages (
    id BIGINT NOT NULL AUTO_INCREMENT PRIMARY KEY,
    session CHAR(32) NOT NULL,
    position BIGINT NOT NULL,               -- counted within the session
    box VARCHAR(40) NOT NULL,               -- all, master, or s.<key id>
    sender CHAR(32) NOT NULL,
    body MEDIUMBLOB NOT NULL,
    bytes INT NOT NULL,
    created BIGINT NOT NULL,
    INDEX tr_messages_box (session, box, position),
    INDEX tr_messages_created (created),
    INDEX tr_messages_sender (session, sender)
);

CREATE TABLE IF NOT EXISTS tr_objects (
    session CHAR(32) NOT NULL,
    id CHAR(32) NOT NULL,
    uploader CHAR(32) NOT NULL,
    bytes BIGINT NOT NULL DEFAULT 0,        -- counted, each chunk for 4 KiB at least
    created BIGINT NOT NULL,
    PRIMARY KEY (session, id),
    INDEX tr_objects_created (created)
);

CREATE TABLE IF NOT EXISTS tr_chunks (
    session CHAR(32) NOT NULL,
    object CHAR(32) NOT NULL,
    idx INT NOT NULL,
    bytes INT NOT NULL,
    PRIMARY KEY (session, object, idx)
);

CREATE TABLE IF NOT EXISTS tr_usage (
    session CHAR(32) NOT NULL,
    installation CHAR(32) NOT NULL,
    bytes BIGINT NOT NULL DEFAULT 0,        -- what the installation stores in the session
    keys_used INT NOT NULL DEFAULT 0,       -- the keys it joined the session with, over its life
    db_bytes BIGINT NOT NULL DEFAULT 0,     -- of those bytes, the ones in the rows of the database
    PRIMARY KEY (session, installation),
    INDEX tr_usage_installation (installation)
);

CREATE TABLE IF NOT EXISTS tr_rate (
    installation CHAR(32) NOT NULL,
    minute BIGINT NOT NULL,
    count INT NOT NULL,
    PRIMARY KEY (installation, minute)
);

CREATE TABLE IF NOT EXISTS tr_transfer (
    installation CHAR(32) NOT NULL,
    day BIGINT NOT NULL,                    -- the day of UTC, counted from 1970
    bytes BIGINT NOT NULL,                  -- the bytes of chunks the installation wrote and read that day
    PRIMARY KEY (installation, day)
);

CREATE TABLE IF NOT EXISTS tr_joins (
    session CHAR(32) NOT NULL,
    hour BIGINT NOT NULL,                   -- the hour of UTC, counted from 1970
    source CHAR(32) NOT NULL,               -- empty for the session, or the bucket of an address of client
    count INT NOT NULL,                     -- the members the session took that hour, from that address
    PRIMARY KEY (session, hour, source)
);

CREATE TABLE IF NOT EXISTS tr_totals (
    name VARCHAR(32) NOT NULL PRIMARY KEY,  -- bytes, bytes.1 to bytes.15: what the relay stores, summed,
                                            -- and db, db.1 to db.15: what the rows of the database hold
    value BIGINT NOT NULL
);

CREATE TABLE IF NOT EXISTS tr_meta (
    name VARCHAR(32) NOT NULL PRIMARY KEY,
    value VARCHAR(64) NOT NULL
);
