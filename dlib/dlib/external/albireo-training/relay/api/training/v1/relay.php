<?php
// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
//
// The relay of Albireo-Training: boxes of sealed messages and chunks of sealed objects per session,
// the lookup of the sessions of an infrastructure. It reads nothing it relays: every
// message and every chunk is sealed end to end by its sender. It keeps no address in its tables,
// authenticates installations by the hash of a 256-bit token, bounds every size before reading,
// limits the rate of each installation and erases what its retention rules expire.
// A session admits only the installations that show the key of its infrastructure, whose hash it
// keeps; a key its owner removed joins no more; an installation joins a session with a few keys
// at a time and a few more over its life, and holds a few open sessions. Every byte stored counts
// against the quota of its session, of the installation that wrote it and of the relay until it is
// erased, and every byte held in the rows of the database (messages and descriptions) against the
// bound of the database too; a member that writes nothing to the master within an hour of joining is
// let go; a key its owner removed still reads and empties its own box, so that its exclusion reaches
// it; the positions of the messages count within each session.
//
// It serves the programs of Albireo-Training alone: a request that a page of a browser sends (an Origin
// header), arrives without HTTPS, uses another method or another type of body is refused; no answer is
// a page, and none can be framed or taken for a document of the website. A session is created only
// with a grant that the operator of the relay signed for the installation (require_grant), so that
// nobody turns the relay into a store of their own; a grant the operator revokes, or an installation
// it bans, closes the sessions they hold at their next request. An object a member uploads is read by
// the owner of the session alone, its uploader included out: a session is no store and no drop for
// its members. The installations are bounded in number, and one that owns and joins no session is
// forgotten after its silence. The database is reached through prepared statements alone, one statement per
// call, in the strict mode of MySQL.
//
// Routes, under index.php/ (PATH_INFO), the token in the header X-Training-Token:
//   POST   installations                               register the token of an installation
//   POST   sessions                                    create a session {lookup, join, id?, description,
//                                                      grant}
//   GET    status                                      counts of the relay, for its operator (X-Training-Operator)
//   GET    sessions?lookup=<hex32>                      the open sessions of an infrastructure
//   GET    sessions/<s>                                state and description of a session
//   GET    sessions/<s>/space                          the room the caller still has in a session
//   DELETE sessions/<s>                                close a session (its owner)
//   POST   sessions/<s>/members                        join with the key of a subscription {key_id, join_key?}
//   DELETE sessions/<s>/members/<key>                  leave (the member) or exclude for good (the owner)
//   POST   sessions/<s>/boxes/<box>                    deposit a message (octet-stream)
//   POST   sessions/<s>/boxes                          deposit several messages of the owner (records)
//   GET    sessions/<s>/boxes/<box>?after=<n>          the messages after a position, a closed session included
//   DELETE sessions/<s>/boxes/<box>?through=<n>        remove the messages read, up to a position
//   PUT    sessions/<s>/objects/<o>/chunks/<n>         write a chunk (octet-stream)
//   GET    sessions/<s>/objects/<o>/chunks/<n>         read a chunk
//   DELETE sessions/<s>/objects/<o>                    drop an object (its uploader or the owner)
//   POST   sessions/<s>/objects                        drop several objects {drop: [ids]}
//   GET    sessions/<s>/poll?key=<k>&own=<n>&all=<n>      the boxes a member reads at a poll, in one request
//   GET    sessions/<s>/poll?master=<n>&space=1           the box of the master and its room, for the owner
//   POST   sessions/<s>/bans                           remove several keys, the owner {keys: [ids]}
// A refusal for lack of room (507), for the rate (429) or for a busy database (503) carries Retry-After,
// and the limit that refused in X-Training-Limit and in its member limit (address, form, registration,
// installation, owner, transfer, joins, database); a limit that waiting does not lift (open sessions, keys of
// an installation) answers 403 or 409. Every answer names the routes a relay of an earlier version lacks in
// X-Training-Relay (poll, bans), which the programs ask only once named.

declare(strict_types=1);

final class relay_error extends Exception
{
    public $status;
    public $code_name;
    public $retry_after;   // seconds before a new attempt may succeed, 0 when none is given
    public $limit;         // the limit that refused a request for the rate or for a busy relay, '' for none

    public function __construct(int $status, string $code, string $message, int $retry_after = 0,
        string $limit = '')
    {
        parent::__construct($message);
        $this->status = $status;
        $this->code_name = $code;
        $this->retry_after = $retry_after;
        $this->limit = $limit;
    }
}

final class training_relay
{
    private $db;
    private $cfg;
    private $installation = null;
    private $doomed = [];   // the folders of objects whose rows the transaction in progress removed
    private $shard = 'bytes';   // the row of the total of the relay that the changes of this request take
    private $db_shard = 'db';   // the row of the total of the database that they take

    public function __construct(array $cfg)
    {
        $defaults = [
            'storage' => '',
            'max_message' => 1 << 20,
            'max_chunk' => (8 << 20) + 4096,
            'max_object' => 2 << 30,
            'max_session' => 4000000000,
            'max_relay' => 40000000000,
            'rate_per_minute' => 240,
            'owner_rate_per_minute' => 1200,   // the requests of an owner on its open session: its master
            'registrations_per_minute' => 600,
            'registrations_per_address' => 20,
            'retention_days' => 14,
            'tombstone_days' => 90,
            'collect_limit' => 256,
            'collect_bytes' => 8 << 20,
            'keys_per_installation' => 4,
            'keys_per_installation_total' => 16,
            'max_member_bytes' => 1 << 30,
            'max_installation_bytes' => 8000000000,
            'member_grace_seconds' => 3600,
            'sessions_per_installation' => 8,
            'members_per_session' => 10000,
            'bans_per_session' => 20000,       // bans of keys no member held that a session keeps (0.10.0)
            'max_chunks' => 512,
            'directory_bytes' => 1 << 20,      // descriptions given in one answer of the directory
            'max_batch' => 4 << 20,            // body of a deposit of several messages
            'min_free_disk' => 2 << 30,        // free space the storage folder keeps
            'max_database_bytes' => 800 << 20, // 0: no bound; the bases of the shared offers hold 1 GB
            'database_owner_margin' => 32 << 20,
            'database_slack' => 128 << 20,     // what information_schema may give beyond the bound
            'max_member_db_bytes' => 8 << 20,  // messages a member keeps in the rows of a session
            'max_owner_db_bytes' => 256 << 20, // messages and description the owner keeps there
            'max_session_unheard_db_bytes' => 16 << 20, // messages of the members its master has not answered
            'max_installation_db_bytes' => 16 << 20,    // messages an installation keeps as a member (0.12.0)
            'lock_wait_seconds' => 20,         // four runs of a transaction stay within the limits of PHP
            'full_retry_seconds' => 120,       // pause given with a quota of a session or an installation
            'relay_retry_seconds' => 600,      // pause given when the relay, its disk or its database is full
            // The operator of the relay: grants for the creation of sessions, revocations and bans.
            'require_grant' => true,           // a session is created with a grant the operator signed
            'relay_name' => '',                // the name the grants of this relay carry (its host)
            'authority_keys' => [],            // public keys (PEM, ECDSA P-256) that sign the grants
            'revoked_grants' => [],            // identifiers of grants whose sessions close
            'banned_installations' => [],      // installations refused, whose sessions close
            // The fingerprints of the identities of the masters whose infrastructures the relay serves: a
            // session is created under the lookup and the key of admission that one of them derives alone.
            // None: every infrastructure whose master holds a grant.
            'masters' => [],
            'max_grant_days' => 400,           // longest validity of a grant
            'operator_token_hash' => '',       // SHA-256 of the token of GET status, '' for no such route
            'require_https' => true,           // a request without HTTPS is refused
            'loopback_without_https' => false, // but from the loopback, for the relay of the tests alone
            'trust_forwarded_proto' => false,  // X-Forwarded-Proto names the scheme: only behind a front
                                               // server of the hosting that sets it itself
            'max_installations' => 100000,     // installations the relay holds (about 35 MB of rows)
            'idle_installation_days' => 60,    // an installation with no session forgotten after this silence
            'unused_installation_hours' => 24, // and one never used after its registration, after these hours
            'evictable_after_seconds' => 3600, // at the bound, one unseen this long makes room for a new one
            'migrate' => true,                 // false: the tables are brought up to date from the command
                                               // line alone (php relay.php migrate <settings>)
            // The bytes of chunks an installation writes and reads in a day of UTC, the owner of an open
            // session taking the second bound, the members a session takes in an hour, and those it takes in an
            // hour from the installations of one address of client; 0: no bound.
            'daily_transfer_bytes' => 32000000000,
            'daily_owner_transfer_bytes' => 400000000000,
            'joins_per_session_hour' => 600,
            'joins_per_address_hour' => 100,
            // The messages of one member that wait in the box of the master, which the master has not read: a
            // member cannot fill the box its master reads at each step; 0: no bound.
            'master_box_per_member' => 64,
        ];
        $this->cfg = array_merge($defaults, $cfg);
        foreach (['authority_keys', 'revoked_grants', 'banned_installations', 'masters'] as $list) {
            if (!is_array($this->cfg[$list])) {
                throw new relay_error(500, 'configuration', 'the setting ' . $list . ' is a list');
            }
        }
        foreach ($this->cfg['masters'] as $fingerprint) {
            if (!is_string($fingerprint) || !self::hex($fingerprint, 64)) {
                throw new relay_error(500, 'configuration', 'a master is named by the 64 hexadecimal digits of the '
                    . 'fingerprint of its identity');
            }
        }
        if ($this->cfg['storage'] === '' || !is_dir($this->cfg['storage'])) {
            throw new relay_error(500, 'storage', 'the storage folder of the relay is missing');
        }
        // The connection speaks utf8mb4 from its start, and runs one statement per call: no text that
        // reaches a statement as a value can add a statement of its own.
        $dsn = (string)$this->cfg['dsn'];
        if (stripos($dsn, 'charset=') === false) {
            $dsn .= ';charset=utf8mb4';
        }
        $options = [
            PDO::ATTR_ERRMODE => PDO::ERRMODE_EXCEPTION,
            PDO::ATTR_EMULATE_PREPARES => false,
            PDO::ATTR_DEFAULT_FETCH_MODE => PDO::FETCH_ASSOC,
            PDO::ATTR_PERSISTENT => false,
        ];
        if (defined('PDO::MYSQL_ATTR_MULTI_STATEMENTS')) {
            $options[PDO::MYSQL_ATTR_MULTI_STATEMENTS] = false;
        }
        try {
            $this->db = new PDO($dsn, $this->cfg['user'], $this->cfg['password'], $options);
        } catch (PDOException $e) {
            // The connections of a shared base are counted (30 at OVHcloud): a client waits a while.
            error_log('training relay: the database refuses a connection: ' . $e->getMessage());
            throw new relay_error(503, 'busy', 'the database of the relay is busy', random_int(5, 30), 'database');
        }
        /*
            What the server logs is read again every ten minutes at most (0.10.0), kept meanwhile in a file of the
            storage folder, so that a request does not pay for it each time.
        */
        $known = PHP_SAPI === 'cli' ? null : $this->server_known();
        // A locking read takes no gap under READ COMMITTED, which spares the transactions of distinct
        // sessions from waiting for each other; a server that logs statements keeps its level.
        if ($known === null) {
            $log = $this->db->query('SELECT @@log_bin, @@binlog_format')->fetch(PDO::FETCH_NUM);
            $statements = $log && (int)$log[0] !== 0 && strtoupper((string)$log[1]) === 'STATEMENT';
        } else {
            $statements = $known['statements'];
        }
        if (!$statements) {
            $this->db->exec('SET SESSION TRANSACTION ISOLATION LEVEL READ COMMITTED');
        }
        // A value out of its column is refused instead of cut: no row is written other than it was given. A
        // transaction waits for a lock lock_wait_seconds at most, so that its four runs end before PHP ends the
        // request (165 s on the shared offers). Both in one statement, apart on a server that refuses the second.
        $mode = "sql_mode = 'STRICT_ALL_TABLES,NO_ZERO_IN_DATE,NO_ZERO_DATE,ERROR_FOR_DIVISION_BY_ZERO,"
            . "NO_ENGINE_SUBSTITUTION'";
        $wait = 'innodb_lock_wait_timeout = ' . max(1, (int)$this->cfg['lock_wait_seconds']);
        try {
            $this->db->exec('SET SESSION ' . $mode . ', ' . $wait);
        } catch (PDOException $e) {
            $this->db->exec('SET SESSION ' . $mode);
            try {
                $this->db->exec('SET SESSION ' . $wait);
            } catch (PDOException $e) {
                error_log('training relay: the wait for a lock keeps the setting of the server');
            }
        }
        if ($known === null && PHP_SAPI !== 'cli') {
            $this->server_noted($statements);
        }
        if ($this->cfg['migrate'] || PHP_SAPI === 'cli') {
            $this->migrate();
        } elseif ($this->schema_version() !== '8') {
            // An account of the database without the right to change its tables: the operator migrates.
            throw new relay_error(503, 'schema', 'the tables of the relay wait for their update', 600, 'database');
        }
        // The totals of the relay and of the database are kept in sixteen rows each, whose sum they are,
        // one drawn for each request, so that the writes of unrelated sessions do not wait for one another.
        $k = random_int(0, 15);
        $this->shard = $k === 0 ? 'bytes' : 'bytes.' . $k;
        $this->db_shard = $k === 0 ? 'db' : 'db.' . $k;
    }

    // The file of the storage folder that keeps what the server logs (0.10.0).
    private function server_file(): string
    {
        return rtrim((string)$this->cfg['storage'], '/') . '/.server.json';
    }

    // What the file keeps, when it was written within ten minutes, null otherwise.
    private function server_known(): ?array
    {
        $text = @file_get_contents($this->server_file());
        $known = is_string($text) && strlen($text) < 256 ? json_decode($text, true) : null;
        if (!is_array($known) || !is_int($known['at'] ?? null) || !is_bool($known['statements'] ?? null)
            || $known['at'] > time() || time() - $known['at'] >= 600) {
            return null;
        }
        return $known;
    }

    // Notes what the server logs, written whole through a file of its own.
    private function server_noted(bool $statements): void
    {
        $file = $this->server_file();
        $temp = $file . '.' . bin2hex(random_bytes(4));
        $text = json_encode(['at' => time(), 'statements' => $statements]);
        if (@file_put_contents($temp, $text) === strlen($text)) {
            if (!@rename($temp, $file)) {
                @unlink($temp);
            }
        } else {
            @unlink($temp);
        }
    }

    private function schema_version(): string
    {
        try {
            $q = $this->db->query("SELECT value FROM tr_meta WHERE name = 'schema'");
            return (string)$q->fetchColumn();
        } catch (PDOException $e) {
            return '';
        }
    }

    private function column_exists(string $table, string $column): bool
    {
        $q = $this->db->prepare('SELECT COUNT(*) FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = DATABASE() '
            . 'AND TABLE_NAME = ? AND COLUMN_NAME = ?');
        $q->execute([$table, $column]);
        return (int)$q->fetchColumn() > 0;
    }

    private function table_exists(string $table): bool
    {
        $q = $this->db->prepare('SELECT COUNT(*) FROM information_schema.TABLES WHERE TABLE_SCHEMA = DATABASE() '
            . 'AND TABLE_NAME = ?');
        $q->execute([$table]);
        return (int)$q->fetchColumn() > 0;
    }

    private function index_exists(string $table, string $index): bool
    {
        $q = $this->db->prepare('SELECT COUNT(*) FROM information_schema.STATISTICS WHERE TABLE_SCHEMA = DATABASE() '
            . 'AND TABLE_NAME = ? AND INDEX_NAME = ?');
        $q->execute([$table, $index]);
        return (int)$q->fetchColumn() > 0;
    }

    /*
        Brings the tables to version 8 (version 4, the grant of each session and the indexes that find the
        installations to forget, version 5 lacking the latter, version 6 the bytes an installation transfers in
        a day and the members a session takes in an hour, by address of client, version 7 the members whose box
        the owner wrote to). One request at a time migrates,
        under a lock of the database, and every step checks what it finds, so that a migration cut short resumes
        where it stopped.
    */
    private function migrate(): void
    {
        if ($this->schema_version() === '8') {
            return;
        }
        $lock = $this->db->query("SELECT GET_LOCK('albireo_training_migration', 60)");
        if ((int)$lock->fetchColumn() !== 1) {
            throw new relay_error(503, 'migration', 'the relay is bringing its tables up to date', 60, 'database');
        }
        try {
            $version = $this->schema_version();
            if ($version === '8') {
                return;
            }
            // Tables without their version: the columns tell it.
            if ($version === '' && $this->column_exists('tr_messages', 'body')) {
                $version = $this->column_exists('tr_messages', 'bytes') ? '2' : '1';
            }
            if ($version === '1') {
                // Version 1 counted positions over the whole relay and kept no size of its messages.
                if (!$this->column_exists('tr_sessions', 'join_hash')) {
                    $this->db->exec('ALTER TABLE tr_sessions ADD COLUMN join_hash CHAR(64) NULL');
                }
                if (!$this->column_exists('tr_sessions', 'next_position')) {
                    $this->db->exec('ALTER TABLE tr_sessions ADD COLUMN next_position BIGINT NOT NULL DEFAULT 0');
                }
                if (!$this->index_exists('tr_sessions', 'tr_sessions_owner')) {
                    $this->db->exec('ALTER TABLE tr_sessions ADD INDEX tr_sessions_owner (owner, state)');
                }
                if (!$this->column_exists('tr_messages', 'id')) {
                    $this->db->exec('ALTER TABLE tr_messages CHANGE position id BIGINT NOT NULL AUTO_INCREMENT');
                }
                if (!$this->column_exists('tr_messages', 'position')) {
                    $this->db->exec('ALTER TABLE tr_messages ADD COLUMN position BIGINT NOT NULL DEFAULT 0');
                }
                if (!$this->column_exists('tr_messages', 'bytes')) {
                    $this->db->exec('ALTER TABLE tr_messages ADD COLUMN bytes INT NOT NULL DEFAULT 0');
                }
                $this->db->exec('UPDATE tr_messages SET position = id, bytes = LENGTH(body) WHERE position = 0');
                if ($this->index_exists('tr_messages', 'tr_messages_box')) {
                    $this->db->exec('ALTER TABLE tr_messages DROP INDEX tr_messages_box');
                }
                $this->db->exec('ALTER TABLE tr_messages ADD INDEX tr_messages_box (session, box, position)');
                if (!$this->index_exists('tr_messages', 'tr_messages_created')) {
                    $this->db->exec('ALTER TABLE tr_messages ADD INDEX tr_messages_created (created)');
                }
                $this->db->exec('UPDATE tr_sessions s SET next_position = '
                    . '(SELECT COALESCE(MAX(m.position), 0) FROM tr_messages m WHERE m.session = s.id)');
                if (!$this->index_exists('tr_objects', 'tr_objects_created')) {
                    $this->db->exec('ALTER TABLE tr_objects ADD INDEX tr_objects_created (created)');
                }
            }
            if ($version !== '' && !$this->index_exists('tr_messages', 'tr_messages_sender')) {
                $this->db->exec('ALTER TABLE tr_messages ADD INDEX tr_messages_sender (session, sender)');
            }
            if ($version !== '') {
                if (!$this->column_exists('tr_members', 'wrote')) {
                    // The members of the tables before version 4 wrote, as far as the relay knows.
                    $this->db->exec('ALTER TABLE tr_members ADD COLUMN wrote TINYINT NOT NULL DEFAULT 1');
                }
                // Also after a migration cut between the two statements.
                $this->db->exec('ALTER TABLE tr_members ALTER COLUMN wrote SET DEFAULT 0');
                if (!$this->index_exists('tr_members', 'tr_members_grace')) {
                    $this->db->exec('ALTER TABLE tr_members ADD INDEX tr_members_grace (wrote, created)');
                }
            }
            if ($this->table_exists('tr_bans') && !$this->column_exists('tr_bans', 'installation')) {
                $this->db->exec("ALTER TABLE tr_bans ADD COLUMN installation CHAR(32) NOT NULL DEFAULT ''");
            }
            if ($this->table_exists('tr_usage') && !$this->column_exists('tr_usage', 'db_bytes')) {
                $this->db->exec('ALTER TABLE tr_usage ADD COLUMN db_bytes BIGINT NOT NULL DEFAULT 0');
            }
            if ($this->table_exists('tr_sessions') && !$this->column_exists('tr_sessions', 'grant_id')) {
                $this->db->exec('ALTER TABLE tr_sessions ADD COLUMN grant_id CHAR(32) NULL');
            }
            if ($this->table_exists('tr_installations') &&
                !$this->index_exists('tr_installations', 'tr_installations_seen')) {
                $this->db->exec('ALTER TABLE tr_installations ADD INDEX tr_installations_seen (last_seen)');
            }
            if ($this->table_exists('tr_members') && !$this->index_exists('tr_members', 'tr_members_by_installation')) {
                $this->db->exec('ALTER TABLE tr_members ADD INDEX tr_members_by_installation (installation)');
            }
            // Version 8: the members whose box the owner wrote to, which alone store objects in the session.
            if ($this->table_exists('tr_members') && !$this->column_exists('tr_members', 'heard')) {
                // The members of the tables before version 8 were heard, as far as the relay knows.
                $this->db->exec('ALTER TABLE tr_members ADD COLUMN heard TINYINT NOT NULL DEFAULT 1');
            }
            // Also after a migration cut between the two statements.
            if ($this->table_exists('tr_members')) {
                $this->db->exec('ALTER TABLE tr_members ALTER COLUMN heard SET DEFAULT 0');
            }
            // The comments go first, those that end a line included, then the statements separated by semicolons.
            $lines = array_filter(explode("\n", (string)file_get_contents(__DIR__ . '/schema.sql')), function ($l) {
                return strpos(ltrim($l), '--') !== 0;
            });
            $text = (string)preg_replace('/\s+--.*$/m', '', implode("\n", $lines));
            foreach (explode(';', $text) as $statement) {
                if (trim($statement) !== '') {
                    $this->db->exec((string)$statement);
                }
            }
            // What every session, every installation and the relay store, counted from the rows.
            $this->db->exec('UPDATE tr_sessions s SET bytes = LENGTH(s.description) '
                . '+ (SELECT COALESCE(SUM(m.bytes), 0) FROM tr_messages m WHERE m.session = s.id) '
                . '+ (SELECT COALESCE(SUM(o.bytes), 0) FROM tr_objects o WHERE o.session = s.id)');
            // The bytes are counted again; the keys of version 3, counted over the life of an installation,
            // stay.
            $this->db->exec('UPDATE tr_usage SET bytes = 0');
            $this->db->exec('INSERT INTO tr_usage (session, installation, bytes, keys_used) '
                . 'SELECT m.session, m.sender, SUM(m.bytes), 0 FROM tr_messages m GROUP BY m.session, m.sender '
                . 'ON DUPLICATE KEY UPDATE tr_usage.bytes = tr_usage.bytes + VALUES(bytes)');
            $this->db->exec('INSERT INTO tr_usage (session, installation, bytes, keys_used) '
                . 'SELECT o.session, o.uploader, SUM(o.bytes), 0 FROM tr_objects o GROUP BY o.session, o.uploader '
                . 'ON DUPLICATE KEY UPDATE tr_usage.bytes = tr_usage.bytes + VALUES(bytes)');
            $this->db->exec('INSERT INTO tr_usage (session, installation, bytes, keys_used) '
                . 'SELECT s.id, s.owner, LENGTH(s.description), 0 FROM tr_sessions s '
                . 'ON DUPLICATE KEY UPDATE tr_usage.bytes = tr_usage.bytes + VALUES(bytes)');
            $this->db->exec('INSERT INTO tr_usage (session, installation, bytes, keys_used) '
                . 'SELECT b.session, b.installation, 0, COUNT(*) FROM tr_members b GROUP BY b.session, b.installation '
                . 'ON DUPLICATE KEY UPDATE tr_usage.keys_used = GREATEST(tr_usage.keys_used, VALUES(keys_used))');
            // Of those bytes, the ones the rows of the database hold: messages and descriptions.
            $this->db->exec('UPDATE tr_usage SET db_bytes = 0');
            $this->db->exec('INSERT INTO tr_usage (session, installation, bytes, keys_used, db_bytes) '
                . 'SELECT m.session, m.sender, 0, 0, SUM(m.bytes) FROM tr_messages m GROUP BY m.session, m.sender '
                . 'ON DUPLICATE KEY UPDATE tr_usage.db_bytes = tr_usage.db_bytes + VALUES(db_bytes)');
            $this->db->exec('INSERT INTO tr_usage (session, installation, bytes, keys_used, db_bytes) '
                . 'SELECT s.id, s.owner, 0, 0, LENGTH(s.description) FROM tr_sessions s '
                . 'ON DUPLICATE KEY UPDATE tr_usage.db_bytes = tr_usage.db_bytes + VALUES(db_bytes)');
            $this->db->exec("DELETE FROM tr_totals WHERE name LIKE 'bytes.%' OR name LIKE 'db.%'");
            $this->db->exec("REPLACE INTO tr_totals (name, value) "
                . "SELECT 'bytes', COALESCE(SUM(bytes), 0) FROM tr_sessions");
            $this->db->exec("REPLACE INTO tr_totals (name, value) "
                . "SELECT 'db', COALESCE(SUM(db_bytes), 0) FROM tr_usage");
            $this->db->exec("REPLACE INTO tr_meta (name, value) VALUES ('schema', '8')");
        } finally {
            $this->db->query("SELECT RELEASE_LOCK('albireo_training_migration')");
        }
    }

    // ------------------------------------------------------------------------------------------

    private static function hex(string $s, int $length): bool
    {
        return strlen($s) === $length && ctype_xdigit($s) && strtolower($s) === $s;
    }

    // The body of the request, read by spool() before the base was opened.
    private static $spooled = null;

    /*
        Reads the body of a request that carries one before the relay opens its base (0.12.0): a client that sends
        its body slowly holds the slot of the gate its request took, never a connection to the base. The body is
        read up to the largest bound of the routes; body() checks the bound of its route.
    */
    public static function spool(string $method, array $cfg): void
    {
        self::$spooled = null;
        if ($method === 'GET') {
            return;
        }
        $most = max(1 << 20, (int)($cfg['max_chunk'] ?? (8 << 20) + 4096), (int)($cfg['max_batch'] ?? 4 << 20),
            (int)($cfg['max_message'] ?? 1 << 20));
        $in = fopen('php://input', 'rb');
        $data = $in === false ? false : stream_get_contents($in, $most + 1);
        if ($in !== false) {
            fclose($in);
        }
        if ($data === false) {
            throw new relay_error(400, 'body', 'the body cannot be read');
        }
        if (strlen($data) > $most) {
            throw new relay_error(413, 'too_large', 'the body exceeds ' . $most . ' bytes');
        }
        self::$spooled = $data;
    }

    private function body(int $max): string
    {
        if (self::$spooled !== null) {
            $data = self::$spooled;
        } else {
            $in = fopen('php://input', 'rb');
            $data = stream_get_contents($in, $max + 1);
            fclose($in);
        }
        if ($data === false) {
            throw new relay_error(400, 'body', 'the body cannot be read');
        }
        if (strlen($data) > $max) {
            throw new relay_error(413, 'too_large', 'the body exceeds ' . $max . ' bytes');
        }
        return $data;
    }

    private function json_body(): array
    {
        $j = json_decode($this->body(1 << 20), true, 8);
        if (!is_array($j)) {
            throw new relay_error(400, 'json', 'the body is not a JSON object');
        }
        return $j;
    }

    private function token_hash(): string
    {
        $token = $_SERVER['HTTP_X_TRAINING_TOKEN'] ?? '';
        if (!self::hex($token, 64)) {
            throw new relay_error(401, 'token', 'a token of 64 hexadecimal digits is expected');
        }
        return hash('sha256', $token);
    }

    // Authenticates the caller; session names the session of the route, if any.
    private function authenticate(?string $session): string
    {
        $hash = $this->token_hash();
        $q = $this->db->prepare('SELECT id, last_seen, created FROM tr_installations WHERE token_hash = ?');
        $q->execute([$hash]);
        $row = $q->fetch();
        if (!$row) {
            throw new relay_error(401, 'unknown', 'this installation is not registered');
        }
        if (in_array($row['id'], $this->cfg['banned_installations'], true)) {
            throw new relay_error(403, 'banned', 'this installation is refused by the operator of the relay');
        }
        $this->installation = $row['id'];
        // The last request of an installation is written to ten minutes at most (0.10.0), a quarter of the time
        // after which an installation unseen makes room when that time is shorter, a minute at least; its first use
        // two minutes after its registration is written at once, which tells a registration used from one never
        // used again.
        $seen = (int)$row['last_seen'];
        $created = (int)$row['created'];
        $every = max(60, min(600, intdiv(max(1, (int)$this->cfg['evictable_after_seconds']), 4)));
        if (time() - $seen > $every || ($seen - $created < 120 && time() - $created >= 120)) {
            $this->db->prepare('UPDATE tr_installations SET last_seen = ? WHERE id = ?')->execute([time(), $row['id']]);
        }
        // The master of an open session reads and drops the objects of its whole cohort: its requests on
        // that session count against a rate of their own, and its other requests against the common one.
        $owner = false;
        if ($session !== null && self::hex($session, 32)) {
            $o = $this->db->prepare("SELECT 1 FROM tr_sessions WHERE id = ? AND owner = ? AND state = 'open'");
            $o->execute([$session, $row['id']]);
            $owner = $o->fetchColumn() !== false;
        }
        $this->rate($owner ? 'o' . substr($row['id'], 1) : $row['id'],
            (int)$this->cfg[$owner ? 'owner_rate_per_minute' : 'rate_per_minute'], $owner ? 'owner' : 'installation');
        return $row['id'];
    }

    /*
        The bytes of chunks an installation writes or reads, counted against its day of UTC: the owner of the
        session takes the larger bound. A transfer refused is not counted, and its pause ends after the day, at a
        moment drawn for it. The day counted is returned, null when nothing was, so that a transfer that fails
        afterwards gives its bytes back (untransfer()).
    */
    private function transfer(string $who, int $bytes, bool $owner): ?int
    {
        $limit = (int)$this->cfg[$owner ? 'daily_owner_transfer_bytes' : 'daily_transfer_bytes'];
        if ($limit <= 0 || $bytes <= 0) {
            return null;
        }
        $day = intdiv(time(), 86400);
        $this->db->prepare('INSERT IGNORE INTO tr_transfer (installation, day, bytes) VALUES (?, ?, 0)')
            ->execute([$who, $day]);
        $u = $this->db->prepare('UPDATE tr_transfer SET bytes = bytes + ? WHERE installation = ? AND day = ? '
            . 'AND bytes + ? <= ?');
        $u->execute([$bytes, $who, $day, $bytes, $limit]);
        if ($u->rowCount() === 0) {
            throw new relay_error(429, 'daily_transfer', 'this installation transferred the bytes of its day: '
                . 'try again the next day', 86400 - time() % 86400 + random_int(0, 600), 'transfer');
        }
        return $day;
    }

    private function untransfer(string $who, int $bytes, ?int $day): void
    {
        if ($day === null) {
            return;
        }
        $this->db->prepare('UPDATE tr_transfer SET bytes = IF(bytes > ?, bytes - ?, 0) WHERE installation = ? '
            . 'AND day = ?')->execute([$bytes, $bytes, $who, $day]);
    }

    private function rate(string $who, int $limit, string $named = 'installation', int $units = 1): void
    {
        // A request refused for the rate is not counted, so that a client waiting gets through again; the
        // pause it receives ends after the minute, at a moment drawn for it, so that the clients refused
        // in one minute do not all come back at its end.
        // One statement counts the request (0.10.0): it inserts the row of the minute, or adds its units to it within
        // the bound, and changes no row past the bound, which the count of the rows it changed tells (0, the
        // connection counting the rows changed, not those found).
        $minute = intdiv(time(), 60);
        $counted = 0;
        if ($limit > 0 && $units <= $limit) {
            $u = $this->db->prepare('INSERT INTO tr_rate (installation, minute, count) VALUES (?, ?, ?) '
                . 'ON DUPLICATE KEY UPDATE count = IF(count + ? <= ?, count + ?, count)');
            $u->execute([$who, $minute, $units, $units, $limit, $units]);
            $counted = $u->rowCount();
        }
        if ($counted === 0) {
            throw new relay_error(429, 'rate', 'too many requests: try again in a minute',
                60 - time() % 60 + random_int(0, 20), $named);
        }
    }

    /*
        The row of a session; locked until the end of the transaction in progress when lock is true. A
        session whose grant the operator revoked, or whose owner it banned, closes at the first request
        that names it, outside a transaction, and reads as closed within one, whatever the route.
    */
    // The columns of a session that the routes read, its description apart (up to 64 KiB, 0.10.0).
    private const SESSION_COLUMNS = 'id, owner, kind, lookup, join_hash, state, created, closed, bytes, '
        . 'next_position, grant_id';

    private function session(string $id, bool $lock = false, bool $raw = false, bool $described = false): array
    {
        if (!self::hex($id, 32)) {
            throw new relay_error(400, 'session', 'a session is named by 32 hexadecimal digits');
        }
        $q = $this->db->prepare('SELECT ' . ($described ? '*' : self::SESSION_COLUMNS) . ' FROM tr_sessions '
            . 'WHERE id = ?' . ($lock ? ' FOR UPDATE' : ''));
        $q->execute([$id]);
        $s = $q->fetch();
        if (!$s) {
            throw new relay_error(404, 'session', 'no such session');
        }
        if (!$raw && $s['state'] === 'open' && $this->withdrawn($s)) {
            if ($this->db->inTransaction()) {
                $s['state'] = 'closed';
            } else {
                $this->close_now($id);
                return $this->session($id, false, true, $described);
            }
        }
        return $s;
    }

    private function open_session(string $id, bool $lock = false): array
    {
        $s = $this->session($id, $lock);
        if ($s['state'] !== 'open') {
            throw new relay_error(410, 'closed', 'the session is closed');
        }
        return $s;
    }

    // Whether the operator withdrew the session: its grant revoked or its owner banned.
    private function withdrawn(array $s): bool
    {
        return in_array((string)($s['grant_id'] ?? ''), $this->cfg['revoked_grants'], true) ||
            in_array($s['owner'], $this->cfg['banned_installations'], true);
    }

    /*
        Runs f in a transaction. A deadlock or a wait for a lock beyond its time rolls the transaction
        back as a whole, and it runs again after a short random pause, four times at most: f writes a
        file last, which gives the same result run again, and the files of the objects it removes go
        after the commit.
    */
    private function transaction(callable $f)
    {
        for ($attempt = 1; ; ++$attempt) {
            $this->doomed = [];
            $this->db->beginTransaction();
            try {
                $out = $f();
                $this->db->commit();
                foreach ($this->doomed as $dir) {
                    self::remove_tree($dir);
                }
                $this->doomed = [];
                return $out;
            } catch (Throwable $e) {
                $this->doomed = [];
                if ($this->db->inTransaction()) {
                    $this->db->rollBack();
                }
                $code = $e instanceof PDOException && isset($e->errorInfo[1]) ? (int)$e->errorInfo[1] : 0;
                if (($code !== 1213 && $code !== 1205) || $attempt >= 4) {
                    throw $e;
                }
                usleep(random_int(1000, 20000) * $attempt);
            }
        }
    }

    private function member_keys(string $session, string $installation): array
    {
        $q = $this->db->prepare('SELECT key_id FROM tr_members WHERE session = ? AND installation = ?');
        $q->execute([$session, $installation]);
        return $q->fetchAll(PDO::FETCH_COLUMN);
    }

    /*
        Counts bytes against the session s, whose row the caller holds locked, against the installation
        that wrote them and against the relay. An installation other than the owner of the session
        stores at most max_member_bytes in it, and every installation max_installation_bytes on the
        relay, so that a member can neither fill a session nor, with a few sessions of its own, the relay.
        The members together store at most max_session, the bytes of the owner apart: the owner writes
        within its own quota, so that members filling a session never silence its master, which drops
        what it refuses.
        Bytes held in the rows of the database, messages and descriptions (rows true), count besides
        against the database: a member keeps at most max_member_db_bytes there in a session, the owner
        max_owner_db_bytes, and the relay as a whole max_database_bytes, the owner of the session given
        database_owner_margin more, so that its master still writes when the members are refused. These
        totals are exact: the quota of a shared base counts what it stores, which information_schema gives
        late. The members of a session whose master has answered none of their keys, which anyone holding the
        lookup of the session can be, keep at most max_session_unheard_db_bytes there together, and an
        installation at most max_installation_db_bytes in the sessions it writes to as a member (0.12.0): keys of
        no standing take neither the base nor the room of the members their master answered.
        The rows of the usage and of the totals are written first, which locks them alone, then read: a
        refusal rolls the transaction back. Every transaction takes the session, the usage and the totals
        in that order and locks no row it has not written; the sums over the rows of a total are reads
        without locks, so that no two transactions wait for each other.
    */
    private function add_bytes(array $s, int $bytes, string $who, bool $rows = false): void
    {
        $this->db->prepare('UPDATE tr_sessions SET bytes = GREATEST(0, bytes + ?) WHERE id = ?')
            ->execute([$bytes, $s['id']]);
        // The change itself, which VALUES(bytes), clamped for a new row, would take to zero when it is negative.
        $held = $rows ? $bytes : 0;
        $this->db->prepare('INSERT INTO tr_usage (session, installation, bytes, keys_used, db_bytes) '
            . 'VALUES (?, ?, GREATEST(0, ?), 0, GREATEST(0, ?)) '
            . 'ON DUPLICATE KEY UPDATE bytes = GREATEST(0, bytes + ?), db_bytes = GREATEST(0, db_bytes + ?)')
            ->execute([$s['id'], $who, $bytes, $held, $bytes, $held]);
        $this->db->prepare('INSERT INTO tr_totals (name, value) VALUES (?, ?) '
            . 'ON DUPLICATE KEY UPDATE value = value + ?')->execute([$this->shard, $bytes, $bytes]);
        if ($rows) {
            $this->db->prepare('INSERT INTO tr_totals (name, value) VALUES (?, ?) '
                . 'ON DUPLICATE KEY UPDATE value = value + ?')->execute([$this->db_shard, $bytes, $bytes]);
        }
        if ($bytes <= 0) {
            return;
        }
        $owner = $who === $s['owner'];
        if ($rows) {
            $d = $this->db->prepare('SELECT db_bytes FROM tr_usage WHERE session = ? AND installation = ?');
            $d->execute([$s['id'], $who]);
            if ((int)$d->fetchColumn() > (int)$this->cfg[$owner ? 'max_owner_db_bytes' : 'max_member_db_bytes']) {
                throw new relay_error(507, 'message_quota', 'this installation holds its messages in the session',
                    (int)$this->cfg['full_retry_seconds']);
            }
            if (!$owner && $this->heard_keys($s['id'], $who) === 0) {
                $m = $this->db->prepare('SELECT COALESCE(SUM(u.db_bytes), 0) FROM tr_usage u WHERE u.session = ? '
                    . 'AND u.installation <> ? AND NOT EXISTS (SELECT 1 FROM tr_members m WHERE m.session = u.session '
                    . 'AND m.installation = u.installation AND m.heard = 1)');
                $m->execute([$s['id'], $s['owner']]);
                if ((int)$m->fetchColumn() > (int)$this->cfg['max_session_unheard_db_bytes']) {
                    throw new relay_error(507, 'message_quota', 'the members their master has not answered hold their '
                        . 'messages in the session', (int)$this->cfg['full_retry_seconds']);
                }
            }
            if (!$owner) {
                $i = $this->db->prepare('SELECT COALESCE(SUM(u.db_bytes), 0) FROM tr_usage u '
                    . 'JOIN tr_sessions t ON t.id = u.session WHERE u.installation = ? AND t.owner <> u.installation');
                $i->execute([$who]);
                if ((int)$i->fetchColumn() > (int)$this->cfg['max_installation_db_bytes']) {
                    throw new relay_error(507, 'message_quota', 'this installation holds its messages in its sessions',
                        (int)$this->cfg['full_retry_seconds']);
                }
            }
            $limit = (int)$this->cfg['max_database_bytes'];
            if ($limit > 0 && $this->database_total() > $limit + ($owner ? (int)$this->cfg['database_owner_margin'] : 0)) {
                throw new relay_error(507, 'database', 'the database of the relay holds its quota',
                    (int)$this->cfg['relay_retry_seconds']);
            }
        }
        if ($who !== $s['owner']) {
            $o = $this->db->prepare('SELECT bytes FROM tr_usage WHERE session = ? AND installation = ?');
            $o->execute([$s['id'], $s['owner']]);
            if ((int)$s['bytes'] - (int)$o->fetchColumn() + $bytes > (int)$this->cfg['max_session']) {
                throw new relay_error(507, 'session_quota', 'the session holds its quota',
                    (int)$this->cfg['full_retry_seconds']);
            }
        }
        $u = $this->db->prepare('SELECT bytes FROM tr_usage WHERE session = ? AND installation = ?');
        $u->execute([$s['id'], $who]);
        if ($who !== $s['owner'] && (int)$u->fetchColumn() > (int)$this->cfg['max_member_bytes']) {
            throw new relay_error(507, 'member_quota', 'this installation holds its quota in the session',
                (int)$this->cfg['full_retry_seconds']);
        }
        $t = $this->db->prepare('SELECT COALESCE(SUM(bytes), 0) FROM tr_usage WHERE installation = ?');
        $t->execute([$who]);
        if ((int)$t->fetchColumn() > (int)$this->cfg['max_installation_bytes']) {
            throw new relay_error(507, 'installation_quota', 'this installation holds its quota on the relay',
                (int)$this->cfg['full_retry_seconds']);
        }
        $q = $this->db->query("SELECT COALESCE(SUM(value), 0) FROM tr_totals "
            . "WHERE name = 'bytes' OR name LIKE 'bytes.%'");
        if ((int)$q->fetchColumn() > (int)$this->cfg['max_relay']) {
            throw new relay_error(507, 'relay_quota', 'the relay holds its quota',
                (int)$this->cfg['relay_retry_seconds']);
        }
    }

    // What a chunk counts against the quotas: its bytes, and 4 KiB at least for its file.
    private static function charged(int $bytes): int
    {
        return max($bytes, 4096);
    }

    private function chunk_path(string $session, string $object, int $index): string
    {
        return $this->cfg['storage'] . '/' . $session . '/' . $object . '/' . $index;
    }

    private static function remove_tree(string $dir): void
    {
        if (!is_dir($dir) || is_link($dir)) {
            return;
        }
        foreach (scandir($dir) as $name) {
            if ($name === '.' || $name === '..') {
                continue;
            }
            $path = $dir . '/' . $name;
            if (is_dir($path) && !is_link($path)) {
                self::remove_tree($path);
            } else {
                @unlink($path);
            }
        }
        @rmdir($dir);
    }

    // Removes the rows of an object; its files go once the transaction commits, so that rows brought back
    // by a rollback keep their files.
    private function drop_object_rows(string $session, string $object): void
    {
        $this->db->prepare('DELETE FROM tr_chunks WHERE session = ? AND object = ?')->execute([$session, $object]);
        $this->db->prepare('DELETE FROM tr_objects WHERE session = ? AND id = ?')->execute([$session, $object]);
        $dir = $this->cfg['storage'] . '/' . $session . '/' . $object;
        if ($this->db->inTransaction()) {
            $this->doomed[] = $dir;
        } else {
            self::remove_tree($dir);
        }
    }

    /*
        The retention rules, a slice at each request. Each row goes in a transaction that locks it first
        and subtracts what it held only when this transaction removed it, so that two cleanups running
        together subtract each byte once.
    */
    private function cleanup(): void
    {
        if (random_int(0, 19) !== 0) {
            return;
        }
        $old = time() - 86400 * (int)$this->cfg['retention_days'];
        // A slice of 200 messages and 50 objects at one request in twenty removes more than the requests
        // add, and keeps the request that runs it short.
        $q = $this->db->prepare('SELECT id, session FROM tr_messages WHERE created < ? ORDER BY created LIMIT 200');
        $q->execute([$old]);
        foreach ($q->fetchAll() as $m) {
            $this->transaction(function () use ($m) {
                $s = $this->db->prepare('SELECT id, owner, bytes FROM tr_sessions WHERE id = ? FOR UPDATE');
                $s->execute([$m['session']]);
                $session = $s->fetch();
                $r = $this->db->prepare('SELECT bytes, sender FROM tr_messages WHERE id = ? FOR UPDATE');
                $r->execute([(int)$m['id']]);
                $row = $r->fetch();
                if (!$row || !$session) {
                    return;
                }
                $this->db->prepare('DELETE FROM tr_messages WHERE id = ?')->execute([(int)$m['id']]);
                $this->add_bytes($session, -(int)$row['bytes'], $row['sender'], true);
            });
        }
        $q = $this->db->prepare('SELECT session, id FROM tr_objects WHERE created < ? LIMIT 50');
        $q->execute([$old]);
        foreach ($q->fetchAll() as $o) {
            $this->transaction(function () use ($o) {
                $s = $this->db->prepare('SELECT id, owner, bytes FROM tr_sessions WHERE id = ? FOR UPDATE');
                $s->execute([$o['session']]);
                $session = $s->fetch();
                $r = $this->db->prepare('SELECT bytes, uploader FROM tr_objects '
                    . 'WHERE session = ? AND id = ? FOR UPDATE');
                $r->execute([$o['session'], $o['id']]);
                $row = $r->fetch();
                if (!$row || !$session) {
                    return;
                }
                $this->drop_object_rows($o['session'], $o['id']);
                $this->add_bytes($session, -(int)$row['bytes'], $row['uploader']);
            });
        }
        $this->db->prepare('DELETE FROM tr_rate WHERE minute < ?')->execute([intdiv(time(), 60) - 5]);
        $this->db->prepare('DELETE FROM tr_transfer WHERE day < ?')->execute([intdiv(time(), 86400) - 2]);
        $this->db->prepare('DELETE FROM tr_joins WHERE hour < ?')->execute([intdiv(time(), 3600) - 2]);
        // An installation that owns no session, takes part in none and stores nothing is forgotten after
        // idle_installation_days of silence, or unused_installation_hours after a registration it never used
        // again: it registers again when it returns, under the same identifier. The walk of the table runs every
        // ten minutes at most, and a setting of 0 counts as 1.
        if ($this->due('forget_installations', 600)) {
            $forget = $this->db->prepare('DELETE FROM tr_installations WHERE (last_seen < ? OR (last_seen - created '
                . '< 120 AND created < ?)) AND ' . self::UNINVOLVED . ' LIMIT 500');
            $forget->execute([time() - 86400 * max(1, (int)$this->cfg['idle_installation_days']),
                time() - 3600 * max(1, (int)$this->cfg['unused_installation_hours'])]);
        }
        // A member that never wrote to the master within its grace leaves the session, so that keys
        // which never subscribe hold no place of a session.
        $this->db->prepare('DELETE FROM tr_members WHERE wrote = 0 AND created < ? LIMIT 500')
            ->execute([time() - (int)$this->cfg['member_grace_seconds']]);
        // A tombstone that expires takes the last rows of its session with it.
        $grave = time() - 86400 * (int)$this->cfg['tombstone_days'];
        $q = $this->db->prepare("SELECT id FROM tr_sessions WHERE state = 'closed' AND closed < ? LIMIT 100");
        $q->execute([$grave]);
        foreach ($q->fetchAll() as $g) {
            $gone = $this->transaction(function () use ($g) {
                $s = $this->db->prepare('SELECT bytes FROM tr_sessions WHERE id = ? FOR UPDATE');
                $s->execute([$g['id']]);
                $bytes = $s->fetchColumn();
                if ($bytes === false) {
                    return false;
                }
                $d = $this->db->prepare('SELECT COALESCE(SUM(db_bytes), 0) FROM tr_usage WHERE session = ? FOR UPDATE');
                $d->execute([$g['id']]);
                $held = (int)$d->fetchColumn();
                foreach (['tr_messages', 'tr_members', 'tr_bans', 'tr_chunks', 'tr_objects', 'tr_usage'] as $table) {
                    $this->db->prepare("DELETE FROM $table WHERE session = ?")->execute([$g['id']]);
                }
                $this->db->prepare('INSERT INTO tr_totals (name, value) VALUES (?, ?) '
                    . 'ON DUPLICATE KEY UPDATE value = value - ?')->execute([$this->shard, -(int)$bytes, (int)$bytes]);
                $this->db->prepare('INSERT INTO tr_totals (name, value) VALUES (?, ?) '
                    . 'ON DUPLICATE KEY UPDATE value = value - ?')->execute([$this->db_shard, -$held, $held]);
                $this->db->prepare('DELETE FROM tr_sessions WHERE id = ?')->execute([$g['id']]);
                return true;
            });
            if ($gone) {
                self::remove_tree($this->cfg['storage'] . '/' . $g['id']);
            }
        }
        // The folders of a session closed lately, which its closing removes after its transaction: a
        // request cut in between leaves them to this sweep, a few at a time.
        $q = $this->db->prepare("SELECT id FROM tr_sessions WHERE state = 'closed' AND closed >= ? "
            . 'ORDER BY closed DESC LIMIT 20');
        $q->execute([time() - 86400 * (int)$this->cfg['retention_days']]);
        foreach ($q->fetchAll(PDO::FETCH_COLUMN) as $closed) {
            if (is_dir($this->cfg['storage'] . '/' . $closed)) {
                self::remove_tree($this->cfg['storage'] . '/' . $closed);
            }
        }
        // The bytes of a chunk wait in the folder of the files in progress until their transaction ends; a
        // request that PHP ends in between leaves them there, removed once they are an hour old.
        $tmp = $this->cfg['storage'] . '/tmp';
        $names = is_dir($tmp) ? @scandir($tmp) : false;
        if (is_array($names)) {
            $swept = 0;
            foreach ($names as $name) {
                $path = $tmp . '/' . $name;
                if ($name === '.' || $name === '..' || !is_file($path)) {
                    continue;
                }
                $at = @filemtime($path);
                if ($at !== false && $at < time() - 3600) {
                    @unlink($path);
                    if (++$swept >= 200) {
                        break;
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------------------------

    public function handle(string $method, string $path): array
    {
        $parts = array_values(array_filter(explode('/', $path), 'strlen'));
        $route = implode('/', array_map(function ($p, $i) {
            return $i === 0 || in_array($p, ['members', 'boxes', 'objects', 'chunks', 'space', 'poll', 'bans'], true)
                ? $p : '*';
        }, $parts, array_keys($parts)));
        // A body comes in the type of its route: sealed bytes for the messages and the chunks, JSON for
        // the others; an empty body may come without a type.
        $binary = in_array($method . ' ' . $route,
            ['POST sessions/*/boxes/*', 'POST sessions/*/boxes', 'PUT sessions/*/objects/*/chunks/*'], true);
        $textual = in_array($method . ' ' . $route, ['POST installations', 'POST sessions', 'POST sessions/*/members',
            'POST sessions/*/objects', 'POST sessions/*/bans'], true);
        if ($binary || $textual) {
            $type = strtolower(trim(explode(';', (string)($_SERVER['CONTENT_TYPE'] ?? ''))[0]));
            $empty = (int)($_SERVER['CONTENT_LENGTH'] ?? 0) === 0;
            if (!($type === '' && $empty) && $type !== ($binary ? 'application/octet-stream' : 'application/json')) {
                throw new relay_error(415, 'type', 'the body of this route is '
                    . ($binary ? 'application/octet-stream' : 'application/json'));
            }
        }
        if ($method === 'POST' && $route === 'installations') {
            return $this->register();
        }
        if ($method === 'GET' && $route === 'status') {
            return $this->status();
        }
        $me = $this->authenticate(count($parts) > 1 && $parts[0] === 'sessions' ? $parts[1] : null);
        $this->cleanup();
        switch ($method . ' ' . $route) {
            case 'POST sessions':
                return $this->create_session($me);
            case 'GET sessions':
                return $this->directory();
            case 'GET sessions/*':
                return $this->describe($parts[1]);
            case 'GET sessions/*/space':
                return $this->space($me, $parts[1]);
            case 'DELETE sessions/*':
                return $this->close_session($me, $parts[1]);
            case 'POST sessions/*/members':
                return $this->join($me, $parts[1]);
            case 'DELETE sessions/*/members/*':
                return $this->leave($me, $parts[1], $parts[3]);
            case 'POST sessions/*/boxes/*':
                return $this->deposit($me, $parts[1], $parts[3]);
            case 'POST sessions/*/boxes':
                return $this->deposit_many($me, $parts[1]);
            case 'GET sessions/*/boxes/*':
                return $this->collect($me, $parts[1], $parts[3]);
            case 'DELETE sessions/*/boxes/*':
                return $this->acknowledge($me, $parts[1], $parts[3]);
            case 'PUT sessions/*/objects/*/chunks/*':
                return $this->put_chunk($me, $parts[1], $parts[3], $parts[5]);
            case 'GET sessions/*/objects/*/chunks/*':
                return $this->get_chunk($me, $parts[1], $parts[3], $parts[5]);
            case 'DELETE sessions/*/objects/*':
                return $this->drop_object($me, $parts[1], $parts[3]);
            case 'POST sessions/*/objects':
                return $this->drop_objects($me, $parts[1]);
            case 'GET sessions/*/poll':
                return $this->poll($me, $parts[1]);
            case 'POST sessions/*/bans':
                return $this->bans($me, $parts[1]);
        }
        throw new relay_error(404, 'route', 'no such route');
    }

    // A bucket of an address of a client, for the rate of its registrations and its share of the joins of a
    // session, named by a hash of that address salted for the relay and for the day, kept nowhere else and erased
    // with the rows of the rate and of the joins.
    private function address_bucket(): string
    {
        return 'a' . substr(hash('sha256', $this->salt() . '|' . intdiv(time(), 86400) . '|'
            . self::address_prefix((string)($_SERVER['REMOTE_ADDR'] ?? ''))), 0, 31);
    }

    // The secret of this relay, drawn at its first use, which keys what it derives for itself alone.
    private function salt(): string
    {
        $q = $this->db->query("SELECT value FROM tr_meta WHERE name = 'salt'");
        $salt = $q->fetchColumn();
        if ($salt === false) {
            $this->db->prepare("INSERT IGNORE INTO tr_meta (name, value) VALUES ('salt', ?)")
                ->execute([bin2hex(random_bytes(16))]);
            $q = $this->db->query("SELECT value FROM tr_meta WHERE name = 'salt'");
            $salt = $q->fetchColumn();
        }
        return (string)$salt;
    }

    // An address of IPv4 whole, one of IPv6 by its first 48 bits: a site of IPv6 is given a /48, every
    // address of which would otherwise count as a client of its own.
    private static function address_prefix(string $address): string
    {
        $packed = @inet_pton($address);
        if ($packed === false) {
            return $address;
        }
        if (strlen($packed) === 16 && substr($packed, 0, 12) === str_repeat("\0", 10) . "\xff\xff") {
            $packed = substr($packed, 12);
        }
        return strlen($packed) === 16 ? bin2hex(substr($packed, 0, 6)) . '::/48' : inet_ntop($packed);
    }

    // An installation that owns no session, takes part in none and stores nothing: the keys it used in a session
    // stay counted against its identifier, which it takes again when it returns.
    private const UNINVOLVED = 'NOT EXISTS (SELECT 1 FROM tr_sessions s WHERE s.owner = tr_installations.id) '
        . 'AND NOT EXISTS (SELECT 1 FROM tr_members m WHERE m.installation = tr_installations.id) '
        . 'AND NOT EXISTS (SELECT 1 FROM tr_usage u WHERE u.installation = tr_installations.id '
        . 'AND (u.bytes > 0 OR u.db_bytes > 0))';

    // Whether the task named is due, at most once every $seconds across the requests that run at once.
    private function due(string $name, int $seconds): bool
    {
        $now = time();
        $u = $this->db->prepare('UPDATE tr_meta SET value = ? WHERE name = ? AND CAST(value AS UNSIGNED) <= ?');
        $u->execute([(string)$now, $name, $now - $seconds]);
        if ($u->rowCount() === 1) {
            return true;
        }
        $i = $this->db->prepare('INSERT IGNORE INTO tr_meta (name, value) VALUES (?, ?)');
        $i->execute([$name, (string)$now]);
        return $i->rowCount() === 1;
    }

    // The number of installations, counted at most once a minute between the registrations that add to it.
    private function installations_count(bool $exact): int
    {
        if (!$exact) {
            $v = explode(' ', (string)$this->db->query("SELECT value FROM tr_meta WHERE name = 'installations'")
                ->fetchColumn());
            if (count($v) === 2 && time() - (int)$v[1] < 60) {
                return (int)$v[0];
            }
        }
        $count = (int)$this->db->query('SELECT COUNT(*) FROM tr_installations')->fetchColumn();
        $this->db->prepare("REPLACE INTO tr_meta (name, value) VALUES ('installations', ?)")
            ->execute([$count . ' ' . time()]);
        return $count;
    }

    private function register(): array
    {
        $hash = $this->token_hash();
        // One client cannot take the registrations of the others.
        $this->rate($this->address_bucket(), (int)$this->cfg['registrations_per_address'], 'registration');
        $this->rate('registrations', (int)$this->cfg['registrations_per_minute'], 'registration');
        $q = $this->db->prepare('SELECT id FROM tr_installations WHERE token_hash = ?');
        $q->execute([$hash]);
        $id = $q->fetchColumn();
        if (!$id) {
            /*
                The installations the relay holds are bounded, so that registrations alone never fill its base.
                At the bound, the installation seen least recently among those that own no session, take part in
                none and store nothing makes room, once unseen for evictable_after_seconds: registrations made in
                numbers push out one another, never an installation at work.
            */
            $max = (int)$this->cfg['max_installations'];
            if ($this->installations_count(false) >= $max) {
                // A bound that nothing could lift a minute ago is not walked again before the minute ends.
                $full = (int)$this->db->query("SELECT value FROM tr_meta WHERE name = 'installations_full'")
                    ->fetchColumn();
                if ($full > time()) {
                    throw new relay_error(507, 'installations', 'the relay holds as many installations as it may',
                        (int)$this->cfg['relay_retry_seconds']);
                }
                if ($this->installations_count(true) >= $max) {
                    $evict = $this->db->prepare('DELETE FROM tr_installations WHERE last_seen < ? AND '
                        . self::UNINVOLVED . ' ORDER BY last_seen LIMIT 1');
                    $evict->execute([time() - max(1, (int)$this->cfg['evictable_after_seconds'])]);
                    if ($evict->rowCount() === 0 || $this->installations_count(true) >= $max) {
                        $this->db->prepare("REPLACE INTO tr_meta (name, value) VALUES ('installations_full', ?)")
                            ->execute([(string)(time() + 60)]);
                        throw new relay_error(507, 'installations', 'the relay holds as many installations as it may',
                            (int)$this->cfg['relay_retry_seconds']);
                    }
                }
            }
            /*
                The identifier comes from the token: an installation that the relay forgot registers again under the
                same one, so that a grant of the operator, which names it, stays valid. Nothing gives the token back
                from the identifier.
            */
            $id = substr(hash('sha256', 'installation|' . $hash), 0, 32);
            // Two registrations of one token at once make one row.
            $insert = $this->db->prepare('INSERT IGNORE INTO tr_installations (id, token_hash, created, last_seen) '
                . 'VALUES (?, ?, ?, ?)');
            $insert->execute([$id, $hash, time(), time()]);
            if ($insert->rowCount() === 1) {
                $this->db->exec("UPDATE tr_meta SET value = CONCAT(CAST(SUBSTRING_INDEX(value, ' ', 1) AS UNSIGNED) "
                    . "+ 1, ' ', SUBSTRING_INDEX(value, ' ', -1)) WHERE name = 'installations'");
            }
        }
        return ['installation' => $id];
    }

    /*
        What the fingerprint of the identity of a master derives, as the programs derive it
        (derive_infrastructure_keys() of core/keys.h): the lookup under which the relay lists the sessions of
        its infrastructure, and the hash of the key that writes a subscription to them.
    */
    private static function infrastructure(string $fingerprint): array
    {
        $salt = 'albireo-training infrastructure';
        return [
            'lookup' => bin2hex(hash_hkdf('sha256', $fingerprint, 16, 'lookup', $salt)),
            'join' => hash('sha256', hash_hkdf('sha256', $fingerprint, 32, 'join', $salt)),
        ];
    }

    private function create_session(string $me): array
    {
        $j = $this->json_body();
        $lookup = $j['lookup'] ?? null;
        $join = $j['join'] ?? null;
        $text = $j['description'] ?? '';
        $description = is_string($text) ? base64_decode($text, true) : false;
        /*
            An infrastructure has one master, whose identity its students pinned: the lookup under which
            its sessions are listed and the key that writes a subscription to them are both derived from
            the fingerprint of that identity, so every session carries them and no session declares a
            kind of its own any more.
        */
        if (!is_string($lookup) || !self::hex($lookup, 32)) {
            throw new relay_error(400, 'lookup', 'a session needs the lookup identifier of its infrastructure');
        }
        if (!is_string($join) || !self::hex($join, 64)) {
            throw new relay_error(400, 'join', 'a session needs the hash of the key that writes to it');
        }
        if ($description === false || $description === '' || strlen($description) > 65536) {
            throw new relay_error(400, 'description', 'the description holds 1 to 65536 bytes');
        }
        $grant = $this->cfg['require_grant'] ? $this->grant($j['grant'] ?? null, $me) : null;
        /*
            A relay whose operator names its masters serves their infrastructures alone: the lookup and the hash
            of the key of admission of the session are those that the identity of one of them derives, so that
            no grant, given or leaked, lists a session of another master on this relay, nor opens a session of
            these masters to another key.
        */
        if (count($this->cfg['masters']) > 0) {
            $served = false;
            foreach ($this->cfg['masters'] as $fingerprint) {
                $keys = self::infrastructure($fingerprint);
                if (hash_equals($keys['lookup'], $lookup) && hash_equals($keys['join'], $join)) {
                    $served = true;
                    break;
                }
            }
            if (!$served) {
                throw new relay_error(403, 'infrastructure', 'this relay serves the infrastructures of its masters '
                    . 'alone');
            }
        }
        // A session is created by its owner, whom the margin of the owners covers when members fill the base.
        $this->check_database(strlen($description), true);
        // The master may name its session, so that its signed description can name it too.
        $id = $j['id'] ?? null;
        if ($id === null) {
            $id = bin2hex(random_bytes(16));
        } elseif (!is_string($id) || !self::hex($id, 32)) {
            throw new relay_error(400, 'id', 'a session is named by 32 hexadecimal digits');
        }
        return $this->transaction(function () use ($me, $lookup, $join, $description, $id, $grant) {
            // The creations of one installation take turns on its row, which a forgetting may have taken since.
            $row = $this->db->prepare('SELECT id FROM tr_installations WHERE id = ? FOR UPDATE');
            $row->execute([$me]);
            if (!$row->fetchColumn()) {
                throw new relay_error(401, 'unknown', 'this installation is not registered');
            }
            $open = $this->db->prepare("SELECT COUNT(*) FROM tr_sessions WHERE owner = ? AND state = 'open'");
            $open->execute([$me]);
            $bound = (int)$this->cfg['sessions_per_installation'];
            if ($grant !== null) {
                $bound = min($bound, (int)$grant['sessions']);
            }
            if ((int)$open->fetchColumn() >= $bound) {
                throw new relay_error(409, 'sessions', 'this installation holds as many open sessions as it may');
            }
            $exists = $this->db->prepare('SELECT COUNT(*) FROM tr_sessions WHERE id = ?');
            $exists->execute([$id]);
            if ((int)$exists->fetchColumn() > 0) {
                throw new relay_error(409, 'id', 'a session of this name exists');
            }
            try {
                $this->db->prepare('INSERT INTO tr_sessions (id, owner, kind, lookup, join_hash, description, state, '
                    . "created, grant_id) VALUES (?, ?, ?, ?, ?, ?, 'open', ?, ?)")
                    ->execute([$id, $me, 'session', $lookup, $join, $description, time(),
                        $grant !== null ? $grant['id'] : null]);
            } catch (PDOException $e) {
                if ((string)$e->getCode() === '23000') {
                    throw new relay_error(409, 'id', 'a session of this name exists');
                }
                throw $e;
            }
            // The description counts against the quotas like any byte the session stores, the database
            // included.
            $this->add_bytes($this->session($id, true), strlen($description), $me, true);
            return ['session' => $id];
        });
    }

    private static function base64url_decode(string $s)
    {
        if ($s === '' || !preg_match('/^[A-Za-z0-9_-]+\z/', $s)) {
            return false;
        }
        return base64_decode(strtr($s, '-_', '+/') . str_repeat('=', (4 - strlen($s) % 4) % 4), true);
    }

    /*
        Checks the grant of a creation of a session: "<payload>.<signature>", both in base64url, the
        payload a JSON object that one of the authority keys signed (ECDSA P-256, SHA-256, DER):
            version 1, relay (relay_name), installation (the caller),
            sessions (open sessions at most), issued and expires (seconds since 1970), id (32
            hexadecimal digits, which a revocation names), name (whom the operator granted, 64 bytes).
        Returns the payload, or refuses the creation (403 grant, or 503 when the relay holds no key).
    */
    private function grant($text, string $me): array
    {
        if ($this->cfg['relay_name'] === '' || count($this->cfg['authority_keys']) === 0) {
            throw new relay_error(503, 'configuration', 'the relay holds no key of its operator', 3600);
        }
        if (!is_string($text) || strlen($text) > 4096 || substr_count($text, '.') !== 1) {
            throw new relay_error(403, 'grant', 'the creation of a session needs a grant of the operator');
        }
        [$payload_text, $signature_text] = explode('.', $text);
        $payload = self::base64url_decode($payload_text);
        $signature = self::base64url_decode($signature_text);
        if ($payload === false || $signature === false || strlen($signature) > 128) {
            throw new relay_error(403, 'grant', 'the grant is not in its form');
        }
        $signed = false;
        foreach ($this->cfg['authority_keys'] as $pem) {
            $key = is_string($pem) ? openssl_pkey_get_public($pem) : false;
            if ($key === false) {
                error_log('training relay: a key of authority_keys cannot be read as a public key');
                continue;
            }
            if (openssl_verify($payload, $signature, $key, OPENSSL_ALGO_SHA256) === 1) {
                $signed = true;
                break;
            }
        }
        if (!$signed) {
            throw new relay_error(403, 'grant', 'the grant is not signed by the operator of the relay');
        }
        $g = json_decode($payload, true, 4);
        $now = time();
        if (!is_array($g) || ($g['version'] ?? null) !== 1 || !is_string($g['id'] ?? null) || !self::hex($g['id'], 32)
            || !is_int($g['issued'] ?? null) || !is_int($g['expires'] ?? null) || !is_int($g['sessions'] ?? null)
            || !is_string($g['relay'] ?? null) || !is_string($g['installation'] ?? null)) {
            throw new relay_error(403, 'grant', 'the grant is not in its form');
        }
        if (!hash_equals((string)$this->cfg['relay_name'], $g['relay'])) {
            throw new relay_error(403, 'grant', 'the grant is for another relay');
        }
        if (!hash_equals($me, $g['installation'])) {
            throw new relay_error(403, 'grant', 'the grant is for another installation');
        }
        if ($g['issued'] > $now + 600 || $g['expires'] <= $now
            || $g['expires'] - $g['issued'] > 86400 * (int)$this->cfg['max_grant_days']) {
            throw new relay_error(403, 'grant', 'the grant has expired or is not valid yet');
        }
        if ($g['sessions'] < 1) {
            throw new relay_error(403, 'grant', 'the grant allows no open session');
        }
        if (in_array($g['id'], $this->cfg['revoked_grants'], true)) {
            throw new relay_error(403, 'grant', 'the grant was revoked');
        }
        return $g;
    }

    /*
        The counts of the relay for its operator, who shows the token whose SHA-256 the settings keep
        (X-Training-Operator): installations, sessions, members, bytes stored, rows of the database,
        free disk and version of the schema. No identifier and no content.
    */
    private function status(): array
    {
        $hash = (string)$this->cfg['operator_token_hash'];
        $token = (string)($_SERVER['HTTP_X_TRAINING_OPERATOR'] ?? '');
        if (!self::hex($hash, 64)) {
            throw new relay_error(404, 'route', 'no such route');
        }
        // The attempts count per address of a client, so that nobody exhausts the rate of the operator.
        $this->rate('s' . substr($this->address_bucket(), 1), 30);
        if (!self::hex($token, 64) || !hash_equals($hash, hash('sha256', $token))) {
            throw new relay_error(401, 'operator', 'the token of the operator is expected');
        }
        $count = function (string $sql): int {
            return (int)$this->db->query($sql)->fetchColumn();
        };
        $free = @disk_free_space($this->cfg['storage']);
        return [
            'schema' => $this->schema_version(),
            'installations' => $count('SELECT COUNT(*) FROM tr_installations'),
            'open_sessions' => $count("SELECT COUNT(*) FROM tr_sessions WHERE state = 'open'"),
            'closed_sessions' => $count("SELECT COUNT(*) FROM tr_sessions WHERE state = 'closed'"),
            'members' => $count('SELECT COUNT(*) FROM tr_members'),
            'bytes' => $count("SELECT COALESCE(SUM(value), 0) FROM tr_totals WHERE name = 'bytes' OR name LIKE 'bytes.%'"),
            'database_rows_bytes' => $this->database_total(),
            'max_relay' => (int)$this->cfg['max_relay'],
            'max_database_bytes' => (int)$this->cfg['max_database_bytes'],
            'free_disk' => $free === false ? -1 : (int)$free,
            'require_grant' => (bool)$this->cfg['require_grant'],
            'masters' => count($this->cfg['masters']),
        ];
    }

    private static function session_view(array $s): array
    {
        return ['session' => $s['id'], 'state' => $s['state'],
                'created' => (int)$s['created'], 'description' => base64_encode($s['description'])];
    }

    private function directory(): array
    {
        /*
            The sessions of one infrastructure, under the lookup identifier the fingerprint of its master
            derives: a student holds that fingerprint from its installation, so it always names the
            lookup it asks for. Without one the relay lists nothing, so that the sessions of an
            infrastructure are not enumerated by whoever registers an installation.
        */
        $lookup = $_GET['lookup'] ?? null;
        if ($lookup === null) {
            return ['sessions' => []];
        }
        if (!is_string($lookup) || !self::hex($lookup, 32)) {
            throw new relay_error(400, 'lookup', 'a lookup identifier holds 32 hexadecimal digits');
        }
        /*
            The revision of the directory of an infrastructure (0.10.0), which a program that holds the answer of that
            revision names (If-None-Match), receiving 304 without the descriptions: the rows its answer depends on are
            read first, without the descriptions, and an answer given whole carries the revision of its own rows.
        */
        $r = $this->db->prepare('SELECT id, created, grant_id, owner, LENGTH(description) AS size FROM tr_sessions '
            . "WHERE lookup = ? AND state = 'open' ORDER BY created DESC, id LIMIT 100");
        $r->execute([$lookup]);
        $tag = $this->directory_tag($lookup, $r->fetchAll());
        if (($_SERVER['HTTP_IF_NONE_MATCH'] ?? '') === $tag) {
            header('ETag: ' . $tag);
            return ['__not_modified' => true];
        }
        $q = $this->db->prepare('SELECT * FROM tr_sessions WHERE lookup = ? '
            . "AND state = 'open' ORDER BY created DESC, id LIMIT 100");
        $q->execute([$lookup]);
        $rows = $q->fetchAll();
        header('ETag: ' . $this->directory_tag($lookup, $rows));
        // Beyond the bound of an answer, a session comes with the size of its description, which
        // GET sessions/<s> gives: thousands of students browsing the directory stay within it.
        $out = [];
        $bytes = 0;
        foreach ($rows as $row) {
            if ($this->withdrawn($row)) {
                continue;
            }
            $view = self::session_view($row);
            $bytes += strlen($view['description']);
            if ($bytes > (int)$this->cfg['directory_bytes']) {
                $view['description'] = '';
                $view['bytes'] = strlen($row['description']);
            }
            $out[] = $view;
        }
        return ['sessions' => $out];
    }

    /*
        The revision of the directory of an infrastructure (0.10.0): what its answer depends on, the sessions it lists
        in their order with the size of their descriptions, which never change, and the bound of the answer, keyed by
        the secret of the relay, so that the revision tells nothing beyond the answer. rows hold id, created, grant_id,
        owner, and size or description.
    */
    private function directory_tag(string $lookup, array $rows): string
    {
        $basis = ['directory 1', $lookup, (string)(int)$this->cfg['directory_bytes']];
        foreach ($rows as $row) {
            if (!$this->withdrawn($row)) {
                $size = isset($row['size']) ? (int)$row['size'] : strlen((string)$row['description']);
                $basis[] = $row['id'] . ' ' . (int)$row['created'] . ' ' . $size;
            }
        }
        return '"' . substr(hash_hmac('sha256', implode("\n", $basis), $this->salt()), 0, 32) . '"';
    }

    private function describe(string $id): array
    {
        return self::session_view($this->session($id, false, false, true));
    }

    private function close_session(string $me, string $id): array
    {
        $s = $this->session($id);
        if ($s['owner'] !== $me) {
            throw new relay_error(403, 'owner', 'only the owner closes a session');
        }
        if ($s['state'] === 'open') {
            $this->close_now($id);
        }
        return ['state' => 'closed'];
    }

    // Closes a session: the objects go at once; the messages stay readable until their retention, so
    // that the last ones reach the members, and count until then.
    private function close_now(string $id): void
    {
        $this->transaction(function () use ($id) {
            $s = $this->session($id, true, true);
            if ($s['state'] !== 'open') {
                return;
            }
            $this->db->prepare("UPDATE tr_sessions SET state = 'closed', closed = ? WHERE id = ?")
                ->execute([time(), $id]);
            $q = $this->db->prepare('SELECT id, uploader, bytes FROM tr_objects WHERE session = ? FOR UPDATE');
            $q->execute([$id]);
            foreach ($q->fetchAll() as $o) {
                $this->drop_object_rows($id, $o['id']);
                $this->add_bytes($s, -(int)$o['bytes'], $o['uploader']);
            }
        });
        self::remove_tree($this->cfg['storage'] . '/' . $id);
    }

    private function join(string $me, string $id): array
    {
        $j = $this->json_body();
        $key = $j['key_id'] ?? '';
        if (!is_string($key) || !self::hex($key, 32)) {
            throw new relay_error(400, 'key', 'a key identifier holds 32 hexadecimal digits');
        }
        $shown = $j['join_key'] ?? null;
        // Outside the transaction first, where a session its operator withdrew closes.
        $this->open_session($id);
        /*
            The keys a session takes in an hour, counted outside the transaction as the rate is, so that the joins
            of other sessions never wait on its row: the share of the address of the client first, so that the
            installations of one address, which anyone holding the published fingerprint may register, cannot
            take the hour of the session whole, then the hour of the session. A key the session holds already
            joins again uncounted, and a join that ends without a new member gives its counts back, so that
            refused attempts cannot use up the hour of a session.
        */
        $bounds = [];
        if ((int)$this->cfg['joins_per_address_hour'] > 0) {
            $bounds[] = [$this->address_bucket(), (int)$this->cfg['joins_per_address_hour'],
                'the session takes no more members from this address this hour'];
        }
        if ((int)$this->cfg['joins_per_session_hour'] > 0) {
            $bounds[] = ['', (int)$this->cfg['joins_per_session_hour'], 'the session takes no more members this hour'];
        }
        $hour = intdiv(time(), 3600);
        $counted = [];
        $give_back = function () use (&$counted, $id, $hour) {
            foreach ($counted as $source) {
                $this->db->prepare('UPDATE tr_joins SET count = count - 1 WHERE session = ? AND hour = ? '
                    . 'AND source = ? AND count > 0')->execute([$id, $hour, $source]);
            }
            $counted = [];
        };
        if ($bounds) {
            $held = $this->db->prepare('SELECT COUNT(*) FROM tr_members WHERE session = ? AND key_id = ?');
            $held->execute([$id, $key]);
            if ((int)$held->fetchColumn() === 0) {
                foreach ($bounds as $bound) {
                    $this->db->prepare('INSERT IGNORE INTO tr_joins (session, hour, source, count) VALUES (?, ?, ?, 0)')
                        ->execute([$id, $hour, $bound[0]]);
                    $u = $this->db->prepare('UPDATE tr_joins SET count = count + 1 WHERE session = ? AND hour = ? '
                        . 'AND source = ? AND count < ?');
                    $u->execute([$id, $hour, $bound[0], $bound[1]]);
                    if ($u->rowCount() === 0) {
                        $give_back();
                        throw new relay_error(429, 'joins', $bound[2], 3600 - time() % 3600 + random_int(0, 120),
                            'joins');
                    }
                    $counted[] = $bound[0];
                }
            }
        }
        $inserted = false;
        $joined = false;
        try {
            $out = $this->join_member($me, $id, $key, $shown, $inserted);
            $joined = $inserted;
            return $out;
        } finally {
            if (!$joined) {
                $give_back();
            }
        }
    }

    // The membership of a key in the transaction of a join; $inserted tells whether it made a new member.
    private function join_member(string $me, string $id, string $key, $shown, bool &$inserted): array
    {
        return $this->transaction(function () use ($me, $id, $key, $shown, &$inserted) {
            $inserted = false;
            $s = $this->open_session($id, true);
            if ($s['owner'] === $me) {
                throw new relay_error(409, 'owner', 'the owner of a session is not one of its members');
            }
            // A session of an earlier relay may lack the hash: it admits nobody.
            if (!is_string($s['join_hash']) || !is_string($shown) || !self::hex($shown, 64) ||
                    !hash_equals($s['join_hash'], hash('sha256', (string)hex2bin($shown)))) {
                throw new relay_error(403, 'join', 'this session admits the installations of its infrastructure only');
            }
            $banned = $this->db->prepare('SELECT COUNT(*) FROM tr_bans WHERE session = ? AND key_id = ?');
            $banned->execute([$id, $key]);
            if ((int)$banned->fetchColumn() > 0) {
                throw new relay_error(403, 'banned', 'the owner removed this key from the session');
            }
            $q = $this->db->prepare('SELECT installation FROM tr_members WHERE session = ? AND key_id = ?');
            $q->execute([$id, $key]);
            $holder = $q->fetchColumn();
            if ($holder && $holder !== $me) {
                throw new relay_error(409, 'key', 'this key belongs to another installation');
            }
            if (!$holder) {
                $mine = $this->db->prepare('SELECT COUNT(*) FROM tr_members WHERE session = ? AND installation = ?');
                $mine->execute([$id, $me]);
                if ((int)$mine->fetchColumn() >= (int)$this->cfg['keys_per_installation']) {
                    throw new relay_error(409, 'keys', 'this installation holds as many keys in the session as it may');
                }
                // The keys a member left count too: an installation cannot cycle through fresh keys. The
                // count is written first, which locks its row alone, then read.
                $this->db->prepare('INSERT INTO tr_usage (session, installation, bytes, keys_used) VALUES (?, ?, 0, 1) '
                    . 'ON DUPLICATE KEY UPDATE keys_used = keys_used + 1')->execute([$id, $me]);
                $used = $this->db->prepare('SELECT keys_used FROM tr_usage WHERE session = ? AND installation = ?');
                $used->execute([$id, $me]);
                if ((int)$used->fetchColumn() > (int)$this->cfg['keys_per_installation_total']) {
                    throw new relay_error(403, 'keys_used',
                        'this installation joined the session with as many keys as it may');
                }
                $count = $this->db->prepare('SELECT COUNT(*) FROM tr_members WHERE session = ?');
                $count->execute([$id]);
                if ((int)$count->fetchColumn() >= (int)$this->cfg['members_per_session']) {
                    throw new relay_error(507, 'members', 'the session holds its members',
                        (int)$this->cfg['full_retry_seconds']);
                }
                $this->db->prepare('INSERT INTO tr_members (session, key_id, installation, created, wrote) '
                    . 'VALUES (?, ?, ?, ?, 0)')->execute([$id, $key, $me, time()]);
                $inserted = true;
            }
            return ['member' => $key];
        });
    }

    private function leave(string $me, string $id, string $key): array
    {
        $this->session($id);
        if (!self::hex($key, 32)) {
            throw new relay_error(400, 'key', 'a key identifier holds 32 hexadecimal digits');
        }
        return $this->transaction(function () use ($me, $id, $key) {
            $s = $this->session($id, true);
            $owner = $s['owner'] === $me;
            $q = $this->db->prepare('SELECT installation, heard FROM tr_members WHERE session = ? AND key_id = ? '
                . 'FOR UPDATE');
            $q->execute([$id, $key]);
            $row = $q->fetch();
            $holder = $row !== false ? $row['installation'] : false;
            $removed = 0;
            if ($holder !== false && ($holder === $me || $owner)) {
                $this->db->prepare('DELETE FROM tr_members WHERE session = ? AND key_id = ?')->execute([$id, $key]);
                $removed = 1;
            }
            if ($owner) {
                // A key the owner removes joins no more, and an installation it removes from the session,
                // left without a key its owner wrote to there (version 8), takes what it stored there with it:
                // its bytes leave the share of the members, keys it holds beside that its owner never answered
                // keeping nothing for it. A member that leaves by itself keeps its messages until their
                // retention, so that its last ones reach the master: the removal of a key its member left after
                // the owner answered it, whose installation the bans name, takes its objects alone.
                // The installation that held the key still reads its own box, where its exclusion waits.
                $left = false;
                if ($holder === false) {
                    $t = $this->db->prepare('SELECT installation FROM tr_bans WHERE session = ? AND key_id = ?');
                    $t->execute([$id, $key]);
                    $former = $t->fetchColumn();
                    if (is_string($former) && $former !== '') {
                        $holder = $former;
                        $left = true;
                    } elseif ($former === false && (int)$this->cfg['bans_per_session'] > 0) {
                        // The bans of keys no member held are bounded by session (0.10.0): past the bound, the
                        // removal of such a key writes nothing, the key joining afterwards as one the relay does
                        // not know.
                        $c = $this->db->prepare("SELECT COUNT(*) FROM tr_bans WHERE session = ? AND installation = ''");
                        $c->execute([$id]);
                        if ((int)$c->fetchColumn() >= (int)$this->cfg['bans_per_session']) {
                            return ['removed' => $removed];
                        }
                    }
                }
                $this->db->prepare('INSERT IGNORE INTO tr_bans (session, key_id, installation, created) '
                    . 'VALUES (?, ?, ?, ?)')->execute([$id, $key, $holder !== false ? $holder : '', time()]);
                if ($holder !== false && $holder !== $me && $this->heard_keys($id, $holder) === 0) {
                    $this->erase_stored($s, $holder, !$left);
                }
            } elseif ($removed === 1 && (int)$row['heard'] === 1) {
                // A member that leaves a key its owner answered (version 8): the key joins no more, nobody else
                // taking it up, and its installation stays named for the removal of the owner, which takes the
                // objects it stored, a departure before the exclusion of the owner keeping none of them.
                $this->db->prepare('INSERT IGNORE INTO tr_bans (session, key_id, installation, created) '
                    . 'VALUES (?, ?, ?, ?)')->execute([$id, $key, $me, time()]);
            }
            return ['removed' => $removed];
        });
    }

    // Erases the messages, unless messages is false, and the objects that the installation who stored in the
    // session s, whose row the caller holds locked.
    private function erase_stored(array $s, string $who, bool $messages = true): void
    {
        $bytes = 0;
        if ($messages) {
            $m = $this->db->prepare('SELECT bytes FROM tr_messages WHERE session = ? AND sender = ? FOR UPDATE');
            $m->execute([$s['id'], $who]);
            foreach ($m->fetchAll(PDO::FETCH_COLUMN) as $b) {
                $bytes += (int)$b;
            }
            $this->db->prepare('DELETE FROM tr_messages WHERE session = ? AND sender = ?')->execute([$s['id'], $who]);
            if ($bytes > 0) {
                $this->add_bytes($s, -$bytes, $who, true);
                $bytes = 0;
            }
        }
        $o = $this->db->prepare('SELECT id, bytes FROM tr_objects WHERE session = ? AND uploader = ? FOR UPDATE');
        $o->execute([$s['id'], $who]);
        foreach ($o->fetchAll() as $row) {
            $this->drop_object_rows($s['id'], $row['id']);
            $bytes += (int)$row['bytes'];
        }
        if ($bytes > 0) {
            $this->add_bytes($s, -$bytes, $who);
        }
    }

    // Whether the installation me held the key that the owner of the session removed.
    private function removed_holder(string $session, string $key, string $me): bool
    {
        $q = $this->db->prepare('SELECT COUNT(*) FROM tr_bans WHERE session = ? AND key_id = ? AND installation = ?');
        $q->execute([$session, $key, $me]);
        return (int)$q->fetchColumn() > 0;
    }

    // Who may deposit in a box and who may read it. A key that the owner removed reads its own box,
    // where its exclusion waits, and nothing else.
    private function box_rights(array $s, string $me, string $box, bool $write): void
    {
        if ($box !== 'all' && $box !== 'master' && !preg_match('/^s\.[0-9a-f]{32}\z/', $box)) {
            throw new relay_error(400, 'box', 'a box is all, master or s.<key>');
        }
        $owner = $s['owner'] === $me;
        $keys = $owner ? [] : $this->member_keys($s['id'], $me);
        if ($write) {
            $ok = $box === 'master' ? count($keys) > 0 : $owner;
        } else {
            $ok = $this->readable($s, $me, $box, $keys);
        }
        if (!$ok) {
            throw new relay_error(403, 'box', 'this installation has no right on this box');
        }
    }

    // Whether the installation me, which holds the keys keys in the session s, reads the box box.
    private function readable(array $s, string $me, string $box, array $keys): bool
    {
        $owner = $s['owner'] === $me;
        if ($box === 'all') {
            return $owner || count($keys) > 0;
        }
        if ($box === 'master') {
            return $owner;
        }
        if (preg_match('/^s\.([0-9a-f]{32})\z/', $box, $m)) {
            return in_array($m[1], $keys, true) || (!$owner && $this->removed_holder($s['id'], $m[1], $me));
        }
        return false;
    }

    private static function position($value): bool
    {
        return is_string($value) && ctype_digit($value) && strlen($value) <= 18;
    }

    private function deposit(string $me, string $id, string $box): array
    {
        $s = $this->open_session($id);
        $this->box_rights($s, $me, $box, true);
        $data = $this->body((int)$this->cfg['max_message']);
        if ($data === '') {
            throw new relay_error(400, 'empty', 'an empty message');
        }
        $this->check_database(strlen($data), $s['owner'] === $me);
        return $this->transaction(function () use ($me, $id, $box, $data) {
            // The position counts within the session: a member learns nothing of the others.
            $s = $this->open_session($id, true);
            // The session locked, the messages of a member waiting for its master are counted exactly.
            $most = (int)$this->cfg['master_box_per_member'];
            if ($box === 'master' && $most > 0) {
                $q = $this->db->prepare("SELECT COUNT(*) FROM tr_messages WHERE session = ? AND sender = ? "
                    . "AND box = 'master'");
                $q->execute([$id, $me]);
                if ((int)$q->fetchColumn() >= $most) {
                    throw new relay_error(507, 'master_box', 'the master has not read the messages this '
                        . 'installation left it yet', (int)$this->cfg['full_retry_seconds']);
                }
            }
            $this->add_bytes($s, strlen($data), $me, true);
            $position = (int)$s['next_position'] + 1;
            $this->db->prepare('UPDATE tr_sessions SET next_position = ? WHERE id = ?')->execute([$position, $id]);
            $this->db->prepare('INSERT INTO tr_messages (session, position, box, sender, body, bytes, created) '
                . 'VALUES (?, ?, ?, ?, ?, ?, ?)')->execute([$id, $position, $box, $me, $data, strlen($data), time()]);
            if ($box === 'master') {
                $this->db->prepare('UPDATE tr_members SET wrote = 1 '
                    . 'WHERE session = ? AND installation = ? AND wrote = 0')->execute([$id, $me]);
            } elseif (strncmp($box, 's.', 2) === 0) {
                // The owner wrote to the box of a key: its installation may store objects in the session.
                $this->db->prepare('UPDATE tr_members SET heard = 1 WHERE session = ? AND key_id = ? AND heard = 0')
                    ->execute([$id, substr($box, 2)]);
            }
            return ['position' => $position];
        });
    }

    private function collect(string $me, string $id, string $box): array
    {
        // A closed session stays readable until the retention of its messages.
        $s = $this->session($id);
        $this->box_rights($s, $me, $box, false);
        $after = $_GET['after'] ?? '0';
        if (!self::position($after)) {
            throw new relay_error(400, 'after', 'after is a position');
        }
        $budget = (int)$this->cfg['collect_bytes'];
        return ['messages' => $this->read_box($s, $box, (int)$after, $budget)[0]];
    }

    /*
        The messages of a box of the session s after a position, collect_limit at most and their bodies within
        budget, which they take from, a first message given while the answer holds none (first); and whether the box
        holds more. A position at or past the last one the session gave reads nothing (0.10.0). The sizes first,
        then the bodies one by one within the bound: memory follows the bound.
    */
    private function read_box(array $s, string $box, int $after, int &$budget, bool $first = true): array
    {
        if ($after >= (int)$s['next_position']) {
            return [[], false];
        }
        $limit = (int)$this->cfg['collect_limit'];
        $q = $this->db->prepare('SELECT id, position, bytes FROM tr_messages '
            . 'WHERE session = ? AND box = ? AND position > ? '
            . 'ORDER BY position LIMIT ' . ($limit + 1));
        $q->execute([$s['id'], $box, $after]);
        $rows = $q->fetchAll();
        $more = count($rows) > $limit;
        if ($more) {
            array_pop($rows);
        }
        $out = [];
        $body = $this->db->prepare('SELECT body FROM tr_messages WHERE id = ?');
        foreach ($rows as $row) {
            if ((int)$row['bytes'] > $budget && (count($out) > 0 || !$first)) {
                $more = true;
                break;
            }
            $body->execute([(int)$row['id']]);
            $data = $body->fetchColumn();
            $body->closeCursor();
            if ($data === false) {
                $more = true;
                break;
            }
            $budget -= (int)$row['bytes'];
            $out[] = [(int)$row['position'], base64_encode((string)$data)];
        }
        return [$out, $more];
    }

    /*
        GET sessions/<s>/poll (0.10.0): the boxes a participant reads at a poll, in one request, each after its
        position and with the rights GET boxes takes, their bodies within the bound of one answer: a member its own
        box (key, own) and the box of all (all), the owner the box of the master (master); and the room of the
        caller (space=1), as GET space gives it. A box the caller may not read is told refused and the others are
        given; a poll that reads nothing is refused as GET boxes is. The state of the session comes with them, a
        closed session still read until the retention of its messages.
    */
    private function poll(string $me, string $id): array
    {
        $s = $this->session($id);
        $owner = $s['owner'] === $me;
        $keys = $owner ? [] : $this->member_keys($id, $me);
        $asked = [];
        $key = $_GET['key'] ?? null;
        $own = $_GET['own'] ?? null;
        if ($key !== null || $own !== null) {
            if (!is_string($key) || !self::hex($key, 32) || !self::position($own)) {
                throw new relay_error(400, 'poll', 'a poll names a key and the position after which it reads its box');
            }
            $asked[] = ['s.' . $key, (int)$own];
        }
        foreach (['all', 'master'] as $box) {
            if (isset($_GET[$box])) {
                if (!self::position($_GET[$box])) {
                    throw new relay_error(400, 'poll', 'a poll reads a box after a position');
                }
                $asked[] = [$box, (int)$_GET[$box]];
            }
        }
        $space = isset($_GET['space']);
        if ($space && $_GET['space'] !== '1') {
            throw new relay_error(400, 'poll', 'space asks the room with 1');
        }
        if (count($asked) === 0 && !$space) {
            throw new relay_error(400, 'poll', 'a poll reads a box or the room');
        }
        // The boxes share the bound of one answer, which gives a first message beyond it to the first box alone that
        // has one, as GET boxes gives it.
        $budget = (int)$this->cfg['collect_bytes'];
        $boxes = [];
        $read = 0;
        $given = 0;
        foreach ($asked as $one) {
            if (!$this->readable($s, $me, $one[0], $keys)) {
                $boxes[] = ['box' => $one[0], 'refused' => 'box'];
                continue;
            }
            ++$read;
            $got = $this->read_box($s, $one[0], $one[1], $budget, $given === 0);
            $given += count($got[0]);
            $boxes[] = ['box' => $one[0], 'messages' => $got[0], 'more' => $got[1]];
        }
        $out = ['state' => $s['state'] === 'open' ? 'open' : 'closed', 'boxes' => $boxes];
        if ($space) {
            if ($owner || count($keys) > 0) {
                $out['space'] = $this->room($s, $me);
                ++$read;
            } else {
                $out['space'] = ['refused' => 'session'];
            }
        }
        if ($read === 0) {
            throw new relay_error(403, 'box', 'this installation has no right on these boxes');
        }
        return $out;
    }

    /*
        POST sessions/<s>/bans {keys} (0.10.0): the owner removes up to 256 keys, each in a transaction of its own as
        DELETE sessions/<s>/members/<key> removes it, so that no lock is held long.
    */
    private function bans(string $me, string $id): array
    {
        $s = $this->session($id);
        if ($s['owner'] !== $me) {
            throw new relay_error(403, 'owner', 'only the owner of the session removes several keys');
        }
        $list = $this->json_body()['keys'] ?? null;
        if (!is_array($list) || count($list) === 0 || count($list) > 256
            || array_keys($list) !== range(0, count($list) - 1)) {
            throw new relay_error(400, 'keys', 'keys lists 1 to 256 keys');
        }
        foreach ($list as $key) {
            if (!is_string($key) || !self::hex($key, 32)) {
                throw new relay_error(400, 'key', 'a key identifier holds 32 hexadecimal digits');
            }
        }
        // Each key past the first counts against the rate of the request as one request of its own (0.10.0): the
        // batch spares requests, not the work of the database. A batch takes half a minute of rate at most, so that
        // the largest one passes within a minute whatever the rate the operator set, the other requests of the owner
        // keeping the other half.
        $keys = array_values(array_unique($list));
        if (count($keys) > 1) {
            $open = $s['state'] === 'open';
            $limit = (int)$this->cfg[$open ? 'owner_rate_per_minute' : 'rate_per_minute'];
            $units = min(count($keys) - 1, max(0, intdiv($limit, 2) - 1));
            if ($units > 0) {
                $this->rate($open ? 'o' . substr($me, 1) : $me, $limit, $open ? 'owner' : 'installation', $units);
            }
        }
        $removed = 0;
        foreach ($keys as $key) {
            $removed += (int)$this->leave($me, $id, $key)['removed'];
        }
        return ['removed' => $removed];
    }

    // What the rows of the database hold in messages and descriptions, exactly, summed over the rows
    // of its total without a lock.
    private function database_total(): int
    {
        $q = $this->db->query("SELECT COALESCE(SUM(value), 0) FROM tr_totals WHERE name = 'db' OR name LIKE 'db.%'");
        return (int)$q->fetchColumn();
    }

    /*
        What the database holds as its tables count it, indexes included, read again every five minutes
        at most: the quota of a shared base counts the whole base. MySQL 8 keeps these figures for a day
        unless the session asks for fresh ones; a server that knows no such setting gives fresh ones.
    */
    private function database_bytes(): int
    {
        $q = $this->db->query("SELECT name, value FROM tr_meta WHERE name IN ('db_bytes', 'db_bytes_at')");
        $meta = [];
        foreach ($q->fetchAll() as $row) {
            $meta[$row['name']] = $row['value'];
        }
        if (isset($meta['db_bytes'], $meta['db_bytes_at']) && time() - (int)$meta['db_bytes_at'] < 300) {
            return (int)$meta['db_bytes'];
        }
        try {
            $this->db->exec('SET SESSION information_schema_stats_expiry = 0');
        } catch (PDOException $e) {
            // MariaDB and MySQL 5.7 read the figures of the tables as they stand.
        }
        $q = $this->db->query('SELECT COALESCE(SUM(DATA_LENGTH + INDEX_LENGTH), 0) FROM information_schema.TABLES '
            . 'WHERE TABLE_SCHEMA = DATABASE()');
        $bytes = (int)$q->fetchColumn();
        $this->db->prepare("REPLACE INTO tr_meta (name, value) VALUES ('db_bytes', ?), ('db_bytes_at', ?)")
            ->execute([(string)$bytes, (string)time()]);
        return $bytes;
    }

    /*
        Refuses, before its transaction, a write of bytes into the rows of the database that has no
        room: the exact total of what the rows hold against max_database_bytes, and the base as its
        tables count it against database_slack more, which covers the indexes and the pages a deletion
        leaves free. The owner of the session keeps a margin, so that its master still decides the rounds
        of a session whose members fill the base. The transaction checks the exact total again.
    */
    private function check_database(int $bytes, bool $owner): void
    {
        $limit = (int)$this->cfg['max_database_bytes'];
        if ($limit <= 0) {
            return;
        }
        if ($owner) {
            $limit += (int)$this->cfg['database_owner_margin'];
        }
        if ($this->database_total() + $bytes > $limit
                || $this->database_bytes() + $bytes > $limit + (int)$this->cfg['database_slack']) {
            throw new relay_error(507, 'database', 'the database of the relay holds its quota',
                (int)$this->cfg['relay_retry_seconds']);
        }
    }

    // The room the relay, its disk and its database leave, by whole MiB, for objects and for messages.
    private function global_room(bool $owner): array
    {
        $q = $this->db->query("SELECT COALESCE(SUM(value), 0) FROM tr_totals "
            . "WHERE name = 'bytes' OR name LIKE 'bytes.%'");
        $relay = (int)$this->cfg['max_relay'] - (int)$q->fetchColumn();
        $objects = $relay;
        $free = @disk_free_space($this->cfg['storage']);
        if ($free !== false && $free - (float)$this->cfg['min_free_disk'] < (float)$objects) {
            $objects = (int)max(0.0, $free - (float)$this->cfg['min_free_disk']);
        }
        $messages = $relay;
        $limit = (int)$this->cfg['max_database_bytes'];
        if ($limit > 0) {
            $limit += $owner ? (int)$this->cfg['database_owner_margin'] : 0;
            $messages = min($messages, $limit - $this->database_total(),
                $limit + (int)$this->cfg['database_slack'] - $this->database_bytes());
        }
        $mib = 1 << 20;
        return ['objects' => max(0, intdiv($objects, $mib) * $mib),
                'messages' => max(0, intdiv($messages, $mib) * $mib)];
    }

    /*
        The room the caller still has in a session: for its objects (files), for its messages (rows
        of the database), and for the objects of the members together, which a master sizes the
        cohort of its rounds on. The figures of the session and of the caller are exact; the room of
        the relay, of its disk and of its database counts by whole MiB, so that a member learns little
        of the other sessions.
    */
    private function space(string $me, string $id): array
    {
        $s = $this->session($id);
        if (!$this->participant($s, $me)) {
            throw new relay_error(403, 'session', 'this installation takes no part in the session');
        }
        return $this->room($s, $me);
    }

    // The room of the participant me in the session s, as GET space gives it.
    private function room(array $s, string $me): array
    {
        $id = $s['id'];
        $owner = $s['owner'] === $me;
        $usage = $this->db->prepare('SELECT bytes FROM tr_usage WHERE session = ? AND installation = ?');
        $usage->execute([$id, $s['owner']]);
        $members = (int)$s['bytes'] - (int)$usage->fetchColumn();
        $usage->closeCursor();
        $usage = $this->db->prepare('SELECT bytes, db_bytes FROM tr_usage WHERE session = ? AND installation = ?');
        $usage->execute([$id, $me]);
        $row = $usage->fetch();
        $mine = $row ? (int)$row['bytes'] : 0;
        $rows = (int)$this->cfg[$owner ? 'max_owner_db_bytes' : 'max_member_db_bytes'] - ($row ? (int)$row['db_bytes'] : 0);
        $t = $this->db->prepare('SELECT COALESCE(SUM(bytes), 0) FROM tr_usage WHERE installation = ?');
        $t->execute([$me]);
        $local = (int)$this->cfg['max_installation_bytes'] - (int)$t->fetchColumn();
        $members_room = (int)$this->cfg['max_session'] - $members;
        if (!$owner) {
            $local = min($local, $members_room, (int)$this->cfg['max_member_bytes'] - $mine);
        }
        $g = $this->global_room($owner);
        $out = [
            'objects' => max(0, min($local, $g['objects'])),
            'messages' => max(0, min($local, $rows, $g['messages'])),
            'members' => max(0, min($members_room, $g['objects'])),
            'member_limit' => (int)$this->cfg['max_member_bytes'],
            'max_object' => (int)$this->cfg['max_object'],
            'max_message' => (int)$this->cfg['max_message'],
            'retry_after' => (int)$this->cfg['full_retry_seconds'],
        ];
        if ($g['objects'] === 0 || $g['messages'] === 0) {
            $out['retry_after'] = (int)$this->cfg['relay_retry_seconds'];
        }
        return $out;
    }

    /*
        Removes the messages of a box up to a position, a thousand at a time: the owner of the session
        those of the boxes of the master, of all and of a student, a member those of its own box, so
        that the database keeps only what remains to be read.
    */
    private function acknowledge(string $me, string $id, string $box): array
    {
        $s = $this->session($id);
        $owner = $s['owner'] === $me;
        if ($box === 'all' || $box === 'master') {
            $ok = $owner;
        } elseif (preg_match('/^s\.([0-9a-f]{32})\z/', $box, $m)) {
            $ok = $owner || in_array($m[1], $this->member_keys($id, $me), true) || $this->removed_holder($id, $m[1], $me);
        } else {
            throw new relay_error(400, 'box', 'a box is all, master or s.<key>');
        }
        if (!$ok) {
            throw new relay_error(403, 'box', 'this installation removes nothing from this box');
        }
        $through = $_GET['through'] ?? '';
        if (!is_string($through) || !ctype_digit($through) || strlen($through) > 18) {
            throw new relay_error(400, 'through', 'through is a position');
        }
        return $this->transaction(function () use ($id, $box, $through) {
            $s = $this->session($id, true);
            $q = $this->db->prepare('SELECT id, sender, bytes FROM tr_messages WHERE session = ? AND box = ? '
                . 'AND position <= ? ORDER BY position LIMIT 1000 FOR UPDATE');
            $q->execute([$id, $box, (int)$through]);
            $ids = [];
            $by = [];
            foreach ($q->fetchAll() as $r) {
                $ids[] = (int)$r['id'];
                $by[(string)$r['sender']] = ($by[(string)$r['sender']] ?? 0) + (int)$r['bytes'];
            }
            foreach (array_chunk($ids, 200) as $part) {
                $this->db->prepare('DELETE FROM tr_messages WHERE id IN ('
                    . implode(', ', array_fill(0, count($part), '?')) . ')')->execute($part);
            }
            foreach ($by as $sender => $bytes) {
                $this->add_bytes($s, -$bytes, (string)$sender, true);
            }
            return ['removed' => count($ids), 'more' => count($ids) === 1000];
        });
    }

    /*
        Deposits several messages of the owner at once, in the box of all and in the boxes of its
        students. The body is a series of records: the length of the name of the box on one byte, that
        name, the length of the message on four bytes in big-endian order, the message. They take
        consecutive positions in one transaction, so that a master reaches thousands of members in a
        few requests.
    */
    private function deposit_many(string $me, string $id): array
    {
        $s = $this->open_session($id);
        if ($s['owner'] !== $me) {
            throw new relay_error(403, 'owner', 'only the owner deposits several messages at once');
        }
        $data = $this->body((int)$this->cfg['max_batch']);
        $items = [];
        $total = 0;
        $n = strlen($data);
        for ($at = 0; $at < $n;) {
            if (count($items) >= 4096) {
                throw new relay_error(400, 'batch', 'a batch holds 4096 messages at most');
            }
            $length = ord($data[$at]);
            ++$at;
            if ($length < 3 || $length > 34 || $at + $length + 4 > $n) {
                throw new relay_error(400, 'batch', 'a record of the batch is cut');
            }
            $box = substr($data, $at, $length);
            $at += $length;
            if ($box !== 'all' && !preg_match('/^s\.[0-9a-f]{32}\z/', $box)) {
                throw new relay_error(400, 'box', 'the owner deposits in all and in the boxes of its students');
            }
            $size = unpack('N', substr($data, $at, 4))[1];
            $at += 4;
            if ($size < 1 || $size > (int)$this->cfg['max_message'] || $at + $size > $n) {
                throw new relay_error(400, 'batch', 'a message of the batch is empty, too large or cut');
            }
            $items[] = [$box, substr($data, $at, $size)];
            $at += $size;
            $total += $size;
        }
        if (!$items) {
            throw new relay_error(400, 'empty', 'an empty batch');
        }
        $this->check_database($total, true);
        return $this->transaction(function () use ($me, $id, $items, $total) {
            $s = $this->open_session($id, true);
            $this->add_bytes($s, $total, $me, true);
            $first = (int)$s['next_position'] + 1;
            $position = $first - 1;
            $now = time();
            $insert = $this->db->prepare('INSERT INTO tr_messages '
                . '(session, position, box, sender, body, bytes, created) VALUES (?, ?, ?, ?, ?, ?, ?)');
            $heard = $this->db->prepare('UPDATE tr_members SET heard = 1 WHERE session = ? AND key_id = ? '
                . 'AND heard = 0');
            foreach ($items as $item) {
                ++$position;
                $insert->execute([$id, $position, $item[0], $me, $item[1], strlen($item[1]), $now]);
                if (strncmp($item[0], 's.', 2) === 0) {
                    $heard->execute([$id, substr($item[0], 2)]);
                }
            }
            $this->db->prepare('UPDATE tr_sessions SET next_position = ? WHERE id = ?')->execute([$position, $id]);
            return ['first' => $first, 'last' => $position];
        });
    }

    // Drops up to 256 objects, each in a transaction of its own; one the caller may not drop, or that is
    // gone already, is passed over.
    private function drop_objects(string $me, string $id): array
    {
        $s = $this->session($id);
        if (!$this->participant($s, $me)) {
            throw new relay_error(403, 'session', 'this installation takes no part in the session');
        }
        $list = $this->json_body()['drop'] ?? null;
        if (!is_array($list) || count($list) > 256) {
            throw new relay_error(400, 'drop', 'drop lists 256 objects at most');
        }
        foreach ($list as $object) {
            if (!is_string($object) || !self::hex($object, 32)) {
                throw new relay_error(400, 'object', 'an object is named by 32 hexadecimal digits');
            }
        }
        $dropped = 0;
        foreach (array_unique($list) as $object) {
            $dropped += $this->transaction(function () use ($me, $id, $object) {
                $s = $this->session($id, true);
                $q = $this->db->prepare('SELECT bytes, uploader FROM tr_objects '
                    . 'WHERE session = ? AND id = ? FOR UPDATE');
                $q->execute([$id, $object]);
                $row = $q->fetch();
                if (!$row || ($row['uploader'] !== $me && $s['owner'] !== $me)) {
                    return 0;
                }
                $this->drop_object_rows($id, $object);
                $this->add_bytes($s, -(int)$row['bytes'], $row['uploader']);
                return 1;
            });
        }
        return ['dropped' => $dropped];
    }

    private function object_ids(string $object, string $index): int
    {
        if (!self::hex($object, 32)) {
            throw new relay_error(400, 'object', 'an object is named by 32 hexadecimal digits');
        }
        if (!ctype_digit($index) || strlen($index) > 6 || (int)$index >= (int)$this->cfg['max_chunks']) {
            throw new relay_error(400, 'chunk', 'a chunk is named by its index, below the bound of an object');
        }
        return (int)$index;
    }

    private function participant(array $s, string $me): bool
    {
        return $s['owner'] === $me || count($this->member_keys($s['id'], $me)) > 0;
    }

    // The keys of the installation in the session whose box its owner wrote to (version 8).
    private function heard_keys(string $session, string $installation): int
    {
        $q = $this->db->prepare('SELECT COUNT(*) FROM tr_members WHERE session = ? AND installation = ? AND heard = 1');
        $q->execute([$session, $installation]);
        return (int)$q->fetchColumn();
    }

    private function put_chunk(string $me, string $id, string $object, string $index): array
    {
        $s = $this->open_session($id);
        $n = $this->object_ids($object, $index);
        if (!$this->participant($s, $me)) {
            throw new relay_error(403, 'session', 'this installation takes no part in the session');
        }
        // A member stores objects once the owner wrote to the box of one of its keys (version 8): keys that
        // anyone holding the published fingerprint may write cannot fill the session before their master
        // answered them. Checked here before the body is read, and again in the transaction of the chunk.
        if ($s['owner'] !== $me && $this->heard_keys($id, $me) === 0) {
            throw new relay_error(403, 'unheard', 'a member stores objects once its master wrote to it');
        }
        $data = $this->body((int)$this->cfg['max_chunk']);
        // Counted before it is stored, so that the bound of the day refuses it at once; a chunk refused afterwards
        // gives its bytes back.
        $day = $this->transfer($me, strlen($data), $s['owner'] === $me);
        $stored = false;
        try {
            $free = @disk_free_space($this->cfg['storage']);
            if ($free !== false && $free - strlen($data) < (float)$this->cfg['min_free_disk']) {
                throw new relay_error(507, 'disk', 'the disk of the relay keeps its reserve',
                    (int)$this->cfg['relay_retry_seconds']);
            }
            // The bytes reach the disk before the transaction, in the folder of the files in progress, and the
            // transaction only names the file in the folder of its object at its end: no row stays locked
            // while a chunk of 8 MiB is written, a refusal removes the file and creates no folder, and the
            // cleanup removes what a request cut short leaves.
            $tmp = $this->cfg['storage'] . '/tmp';
            if (!is_dir($tmp) && !@mkdir($tmp, 0700, true) && !is_dir($tmp)) {
                throw new relay_error(500, 'storage', 'the chunk cannot be stored');
            }
            $temp = $tmp . '/' . $id . '.' . $object . '.' . $n . '.' . bin2hex(random_bytes(8));
            if (@file_put_contents($temp, $data, LOCK_EX) !== strlen($data)) {
                @unlink($temp);
                throw new relay_error(500, 'storage', 'the chunk cannot be stored');
            }
            try {
                $out = $this->store_chunk($me, $id, $object, $n, strlen($data), $temp);
                $stored = true;
                return $out;
            } finally {
                @unlink($temp);
            }
        } finally {
            if (!$stored) {
                $this->untransfer($me, strlen($data), $day);
            }
        }
    }

    private function store_chunk(string $me, string $id, string $object, int $n, int $length, string $temp): array
    {
        return $this->transaction(function () use ($me, $id, $object, $n, $length, $temp) {
            $s = $this->open_session($id, true);
            // The session locked, as the removal of a key locks it: a key removed meanwhile stores nothing more.
            if ($s['owner'] !== $me && $this->heard_keys($id, $me) === 0) {
                throw new relay_error(403, 'unheard', 'a member stores objects once its master wrote to it');
            }
            $q = $this->db->prepare('SELECT uploader, bytes FROM tr_objects WHERE session = ? AND id = ? FOR UPDATE');
            $q->execute([$id, $object]);
            $o = $q->fetch();
            if ($o && $o['uploader'] !== $me) {
                throw new relay_error(403, 'object', 'the object belongs to another installation');
            }
            $old = $this->db->prepare('SELECT bytes FROM tr_chunks WHERE session = ? AND object = ? AND idx = ?');
            $old->execute([$id, $object, $n]);
            $before = $old->fetchColumn();
            $previous = $before === false ? 0 : self::charged((int)$before);
            $size = ($o ? (int)$o['bytes'] : 0) - $previous + self::charged($length);
            if ($size > (int)$this->cfg['max_object']) {
                throw new relay_error(413, 'object', 'the object exceeds its bound');
            }
            $this->add_bytes($s, self::charged($length) - $previous, $me);
            if (!$o) {
                $this->db->prepare('INSERT INTO tr_objects (session, id, uploader, bytes, created) '
                    . 'VALUES (?, ?, ?, ?, ?)')->execute([$id, $object, $me, $size, time()]);
            } else {
                $this->db->prepare('UPDATE tr_objects SET bytes = ? WHERE session = ? AND id = ?')
                    ->execute([$size, $id, $object]);
            }
            $this->db->prepare('REPLACE INTO tr_chunks (session, object, idx, bytes) VALUES (?, ?, ?, ?)')
                ->execute([$id, $object, $n, $length]);
            // The file is renamed last: a refusal above leaves the old file, and the rows go back with
            // the transaction. A second name keeps the bytes for a transaction run again, a copy where
            // the file system takes no hard link.
            $path = $this->chunk_path($id, $object, $n);
            $dir = dirname($path);
            if (!is_dir($dir) && !@mkdir($dir, 0700, true) && !is_dir($dir)) {
                throw new relay_error(500, 'storage', 'the chunk cannot be stored');
            }
            $copy = $temp . '.' . bin2hex(random_bytes(4));
            if ((!@link($temp, $copy) && !@copy($temp, $copy)) || !@rename($copy, $path)) {
                @unlink($copy);
                throw new relay_error(500, 'storage', 'the chunk cannot be stored');
            }
            return ['bytes' => $length];
        });
    }

    private function get_chunk(string $me, string $id, string $object, string $index): array
    {
        $s = $this->open_session($id);
        $n = $this->object_ids($object, $index);
        if (!$this->participant($s, $me)) {
            throw new relay_error(403, 'session', 'this installation takes no part in the session');
        }
        /*
            The objects of the owner go to every member, the object of a member to the owner alone: no member,
            its uploader included, reads it back, so that a session is no store and no drop for anyone. The chunk
            and the uploader of its object are read in one statement (0.12.0): a chunk whose object a transaction
            commits between two reads is never served without its uploader checked.
        */
        $q = $this->db->prepare('SELECT c.bytes, o.uploader FROM tr_chunks c JOIN tr_objects o '
            . 'ON o.session = c.session AND o.id = c.object WHERE c.session = ? AND c.object = ? AND c.idx = ?');
        $q->execute([$id, $object, $n]);
        $row = $q->fetch();
        if (!$row) {
            throw new relay_error(404, 'chunk', 'no such chunk');
        }
        if ($row['uploader'] !== $s['owner'] && $s['owner'] !== $me) {
            throw new relay_error(403, 'object', 'the object of a member goes to the owner of the session alone');
        }
        $bytes = $row['bytes'];
        $day = $this->transfer($me, (int)$bytes, $s['owner'] === $me);
        $data = @file_get_contents($this->chunk_path($id, $object, $n));
        if ($data === false) {
            $this->untransfer($me, (int)$bytes, $day);
            throw new relay_error(404, 'chunk', 'no such chunk');
        }
        return ['__binary' => $data];
    }

    private function drop_object(string $me, string $id, string $object): array
    {
        $s = $this->session($id);
        $this->object_ids($object, '0');
        $q = $this->db->prepare('SELECT uploader, bytes FROM tr_objects WHERE session = ? AND id = ?');
        $q->execute([$id, $object]);
        $o = $q->fetch();
        if (!$o) {
            return ['removed' => 0];
        }
        if ($o['uploader'] !== $me && $s['owner'] !== $me) {
            throw new relay_error(403, 'object', 'only its uploader or the owner drops an object');
        }
        return $this->transaction(function () use ($id, $object) {
            $s = $this->session($id, true);
            $q = $this->db->prepare('SELECT bytes, uploader FROM tr_objects WHERE session = ? AND id = ? FOR UPDATE');
            $q->execute([$id, $object]);
            $row = $q->fetch();
            if (!$row) {
                return ['removed' => 0];
            }
            $this->drop_object_rows($id, $object);
            $this->add_bytes($s, -(int)$row['bytes'], $row['uploader']);
            return ['removed' => 1];
        });
    }
}

// Whether the request came over HTTPS, as the web server tells it; X-Forwarded-Proto, which any client may
// send, counts only when the settings say that a front server of the hosting sets it itself.
/*
    The gate of the relay, which every request passes before the relay opens its database: the requests of one
    address of client in a minute; the requests out of form it sends (a route, a part of a route, a token, a type
    or a size of body that no program of Albireo-Training sends, a token of the operator that fails), past which
    its requests out of form are refused for a while, its other requests going on; its registrations in an hour;
    and the requests that run at once, of all the addresses together and of each. Its counters live in the folder
    gate/ of the storage folder, under a hash of the address salted for the relay and for the day, as the rates of
    the database: no address is written. A flood of requests of garbage or of tokens, from one address or from
    many, opens no connection of the base; the requests at once of all the addresses stay under the connections a
    shared base takes, and one address takes no more than its share of them, which a few addresses together may
    still hold. A request a page of a browser sends (Origin, Sec-Fetch-*) is refused and counts against no one,
    nor does a refusal a program of Albireo-Training may draw (an installation the relay forgot, or banned), so
    that nobody sharing the address of a client closes it. REMOTE_ADDR names the client: behind a front server of
    the hosting, the front gives the address of the client. A bound at 0 is off; a gate whose files cannot be
    written lets the requests through, the bounds of the database still applying, and says so in the log of the
    server.
*/
final class training_relay_gate
{
    // A counter: the key of the address (16 bytes), then the minute and the number of its requests, the minute
    // and the number of its refusals, the time until which it is refused, the hour and the number of its
    // registrations, and a word kept for later.
    private const RECORD = 48;
    private const SHARDS = 16;
    private const RECORDS = 512;
    private const PROBES = 8;

    private $cfg;
    private $dir = '';
    private $key = '';
    // The file of the slot this request holds, its lock released with the end of the request.
    private static $slot = null;

    public function __construct(array $cfg)
    {
        $this->cfg = array_merge([
            'gate' => true,
            'gate_requests_per_minute' => 6000,
            'gate_failures_per_minute' => 60,
            'gate_block_seconds' => 600,
            'gate_registrations_per_hour' => 60,
            'gate_concurrent' => 24,
            'gate_concurrent_per_address' => 8,
            'storage' => '',
            'max_message' => 1 << 20,
            'max_chunk' => (8 << 20) + 4096,
            'max_batch' => 4 << 20,
            'max_chunks' => 512,
            'operator_token_hash' => '',
        ], $cfg);
        if (!$this->cfg['gate'] || $this->cfg['storage'] === '' || !is_dir($this->cfg['storage'])) {
            return;
        }
        $dir = $this->cfg['storage'] . '/gate';
        if (!is_dir($dir) && !@mkdir($dir, 0700) && !is_dir($dir)) {
            error_log('training relay: the gate cannot make its folder; requests pass without it');
            return;
        }
        $salt = $this->salt($dir);
        if ($salt === '') {
            error_log('training relay: the gate cannot read its salt; requests pass without it');
            return;
        }
        $this->dir = $dir;
        $this->key = substr(hash_hmac('sha256', intdiv(time(), 86400) . '|'
            . self::address_prefix((string)($_SERVER['REMOTE_ADDR'] ?? '')), $salt, true), 0, 16);
    }

    /*
        The salt of the gate, made once in its folder, readable by the account of the website alone: written whole
        aside, then renamed into place, so that a request cut short leaves no salt in part; a salt out of its size
        is made again.
    */
    private function salt(string $dir): string
    {
        $path = $dir . '/salt';
        for ($attempt = 0; $attempt < 2; ++$attempt) {
            $salt = @file_get_contents($path);
            if (is_string($salt) && strlen($salt) === 32) {
                return $salt;
            }
            $aside = $path . '.' . bin2hex(random_bytes(8));
            if (@file_put_contents($aside, random_bytes(32), LOCK_EX) === 32) {
                @chmod($aside, 0600);
                // Two requests that make it at once each rename theirs; the last one stays, and both read it.
                @rename($aside, $path);
            }
            @unlink($aside);
        }
        $salt = @file_get_contents($path);
        return is_string($salt) && strlen($salt) === 32 ? $salt : '';
    }

    // An address of IPv4 whole, one of IPv6 by its first 48 bits, as the rates of the database count them.
    public static function address_prefix(string $address): string
    {
        $packed = @inet_pton($address);
        if ($packed === false) {
            return $address;
        }
        if (strlen($packed) === 16 && substr($packed, 0, 12) === str_repeat("\0", 10) . "\xff\xff") {
            $packed = substr($packed, 12);
        }
        return strlen($packed) === 16 ? bin2hex(substr($packed, 0, 6)) . '::/48' : inet_ntop($packed);
    }

    /*
        Refuses as no route a route that holds an escape or a byte outside the printable ASCII (0.19.0), whether the
        gate is on or not: PHP decodes the escapes of a path, and a server may cut the path it gives at a NUL byte so
        decoded, which would make another route of it. The route the relay reads ends the path of the request as it
        came, the part where the relay is installed, which may hold escapes and letters of any language, left aside;
        a route that does not end it was decoded.
    */
    private static function printable_route(string $path): void
    {
        $uri = (string)($_SERVER['REQUEST_URI'] ?? '');
        $query = strpos($uri, '?');
        $raw = $query === false ? $uri : substr($uri, 0, $query);
        if (strpos($path, '%') !== false || preg_match('/[^\x21-\x7e]/', $path) ||
            ($uri !== '' && $path !== '' && substr($raw, -strlen($path)) !== $path)) {
            throw new relay_error(404, 'route', 'no such route');
        }
    }

    /*
        Checks a request before the relay opens its database, and takes the slot it runs in; throws the refusal of
        the relay, with the pause before a new attempt where waiting lifts it. The path is the route as the relay
        reads it.
    */
    public function admit(string $method, string $path): void
    {
        if ($this->dir === '') {
            self::printable_route($path);
            return;
        }
        $now = time();
        $limit = (int)$this->cfg['gate_requests_per_minute'];
        $blocked = 0;
        $this->update(function (array &$r) use ($now, $limit, &$blocked): ?relay_error {
            $blocked = $r['blocked'];
            $minute = intdiv($now, 60);
            if ($r['minute'] !== $minute) {
                $r['minute'] = $minute;
                $r['requests'] = 0;
            }
            ++$r['requests'];
            if ($limit > 0 && $r['requests'] > $limit) {
                return new relay_error(429, 'rate', 'too many requests from this address: try again in a minute',
                    60 - $now % 60 + random_int(0, 10), 'address');
            }
            return null;
        });
        try {
            self::printable_route($path);
            $route = $this->route($method, $path);
            $hex64 = function ($s): bool {
                return is_string($s) && strlen($s) === 64 && ctype_xdigit($s) && strtolower($s) === $s;
            };
            if ($route === 'GET status') {
                // The counts of the operator: a relay without the hash of its token has no such route.
                if (!$hex64((string)$this->cfg['operator_token_hash'])) {
                    throw new relay_error(404, 'route', 'no such route');
                }
                if (!$hex64($_SERVER['HTTP_X_TRAINING_OPERATOR'] ?? '')) {
                    throw new relay_error(401, 'operator', 'the token of the operator is expected');
                }
            } elseif (!$hex64($_SERVER['HTTP_X_TRAINING_TOKEN'] ?? '')) {
                throw new relay_error(401, 'token', 'a token of 64 hexadecimal digits is expected');
            }
            $length = (int)($_SERVER['CONTENT_LENGTH'] ?? 0);
            $bound = self::body_bound($route, $this->cfg);
            if ($length < 0 || $length > $bound) {
                throw new relay_error(413, 'too_large', 'the body exceeds ' . $bound . ' bytes');
            }
        } catch (relay_error $e) {
            // An address past its requests out of form is told to wait, for those alone.
            if ($blocked > $now) {
                throw new relay_error(429, 'refused', 'this address sent too many requests out of form: try again '
                    . 'later', $blocked - $now, 'form');
            }
            throw $e;
        }
        if ($route === 'POST installations' && (int)$this->cfg['gate_registrations_per_hour'] > 0) {
            $most = (int)$this->cfg['gate_registrations_per_hour'];
            $this->update(function (array &$r) use ($now, $most): ?relay_error {
                $hour = intdiv($now, 3600);
                if ($r['hour'] !== $hour) {
                    $r['hour'] = $hour;
                    $r['registrations'] = 0;
                }
                if ($r['registrations'] >= $most) {
                    return new relay_error(429, 'registrations', 'too many registrations from this address: try '
                        . 'again in an hour', 3600 - $now % 3600 + random_int(0, 60), 'registration');
                }
                ++$r['registrations'];
                return null;
            });
        }
        $this->take_slot();
    }

    /*
        Counts a refusal that no program of Albireo-Training draws (out_of_form()) against the address, unless a page
        of a browser sent the request (browser_request()).
    */
    public function refusal(relay_error $e): void
    {
        if ($this->dir === '' || (int)$this->cfg['gate_failures_per_minute'] <= 0 || !self::out_of_form($e) ||
            self::browser_request()) {
            return;
        }
        $now = time();
        $most = (int)$this->cfg['gate_failures_per_minute'];
        $block = max(1, (int)$this->cfg['gate_block_seconds']);
        try {
            $this->update(function (array &$r) use ($now, $most, $block): ?relay_error {
                $minute = intdiv($now, 60);
                if ($r['fail_minute'] !== $minute) {
                    $r['fail_minute'] = $minute;
                    $r['failures'] = 0;
                }
                if (++$r['failures'] > $most) {
                    $r['blocked'] = $now + $block;
                }
                return null;
            });
        } catch (Throwable $t) {
            error_log('training relay: the gate cannot count a refusal: ' . $t->getMessage());
        }
    }

    /*
        Whether a refusal of the relay is one that no program of Albireo-Training draws: a request out of form. An
        installation the relay forgot (401 unknown), or banned, and a transport out of HTTPS are no such refusal: the
        students behind one address all draw 401 unknown once the relay forgot them, and none of them closes the
        address. Tokens the relay does not know stay within the requests and the slots of their address.
    */
    public static function out_of_form(relay_error $e): bool
    {
        return in_array($e->status, [400, 405, 413, 415], true)
            || ($e->status === 401 && in_array($e->code_name, ['token', 'operator'], true))
            || ($e->status === 404 && $e->code_name === 'route');
    }

    // Whether a page of a browser sent the request: the headers a browser adds, which a page cannot take away.
    public static function browser_request(): bool
    {
        foreach (['HTTP_ORIGIN', 'HTTP_SEC_FETCH_SITE', 'HTTP_SEC_FETCH_MODE', 'HTTP_SEC_FETCH_DEST'] as $header) {
            if (isset($_SERVER[$header])) {
                return true;
            }
        }
        return false;
    }

    /*
        The route of a request as the relay matches it, with the refusals the relay gives a route it does not know
        and the parts it reads out of form: a session, a key and an object are named by 32 hexadecimal digits, a box
        is all, master or s.<key>, and a chunk by its index, below the bound of an object.
    */
    private function route(string $method, string $path): string
    {
        $parts = array_values(array_filter(explode('/', $path), 'strlen'));
        $count = count($parts);
        $route = $method . ' ' . implode('/', array_map(function ($p, $i) {
            return $i === 0 || in_array($p, ['members', 'boxes', 'objects', 'chunks', 'space', 'poll', 'bans'], true)
                ? $p : '*';
        }, $parts, array_keys($parts)));
        $known = ['POST installations', 'GET status', 'POST sessions', 'GET sessions', 'GET sessions/*',
            'GET sessions/*/space', 'DELETE sessions/*', 'POST sessions/*/members', 'DELETE sessions/*/members/*',
            'POST sessions/*/boxes/*', 'POST sessions/*/boxes', 'GET sessions/*/boxes/*', 'DELETE sessions/*/boxes/*',
            'PUT sessions/*/objects/*/chunks/*', 'GET sessions/*/objects/*/chunks/*', 'DELETE sessions/*/objects/*',
            'POST sessions/*/objects', 'GET sessions/*/poll', 'POST sessions/*/bans'];
        if (!in_array($route, $known, true)) {
            throw new relay_error(404, 'route', 'no such route');
        }
        $hex = function (string $s): bool {
            return strlen($s) === 32 && ctype_xdigit($s) && strtolower($s) === $s;
        };
        if ($count > 1 && !$hex($parts[1])) {
            throw new relay_error(400, 'session', 'a session is named by 32 hexadecimal digits');
        }
        if ($count > 3 && $parts[2] === 'members' && !$hex($parts[3])) {
            throw new relay_error(400, 'key', 'a key identifier holds 32 hexadecimal digits');
        }
        if ($count > 3 && $parts[2] === 'boxes' && $parts[3] !== 'all' && $parts[3] !== 'master'
            && !(strncmp($parts[3], 's.', 2) === 0 && $hex(substr($parts[3], 2)))) {
            throw new relay_error(400, 'box', 'a box is all, master or s.<key>');
        }
        if ($count > 3 && $parts[2] === 'objects' && !$hex($parts[3])) {
            throw new relay_error(400, 'object', 'an object is named by 32 hexadecimal digits');
        }
        if ($count === 6 && (!ctype_digit($parts[5]) || strlen($parts[5]) > 6
            || (int)$parts[5] >= (int)$this->cfg['max_chunks'])) {
            throw new relay_error(400, 'chunk', 'a chunk is named by its index, below the bound of an object');
        }
        return $route;
    }

    // The largest body a route takes: sealed bytes for the messages and the chunks, JSON for the others.
    public static function body_bound(string $route, array $cfg): int
    {
        switch ($route) {
            case 'POST sessions/*/boxes/*':
                return (int)$cfg['max_message'];
            case 'POST sessions/*/boxes':
                return (int)$cfg['max_batch'];
            case 'PUT sessions/*/objects/*/chunks/*':
                return (int)$cfg['max_chunk'];
            case 'POST installations':
            case 'POST sessions':
            case 'POST sessions/*/members':
            case 'POST sessions/*/objects':
                return 1 << 20;
            case 'POST sessions/*/bans':
                return 64 << 10;
        }
        return 0;
    }

    /*
        Takes one of the slots of the requests that run at once, among those of the address of the client, which
        its key draws: none free answers that the relay is busy, with a short pause. A file system without locks
        takes no slot. The slot covers the whole request, the reading of its body and the sending of its answer
        included, so that slow clients hold a bounded number of the processes of PHP.
    */
    private function take_slot(): void
    {
        $all = (int)$this->cfg['gate_concurrent'];
        if ($this->dir === '' || $all <= 0) {
            return;
        }
        $mine = max(1, min($all, (int)$this->cfg['gate_concurrent_per_address']));
        $first = unpack('N', substr($this->key, 0, 4))[1] % $all;
        $start = random_int(0, $mine - 1);
        for ($i = 0; $i < $mine; ++$i) {
            $slot = ($first + ($start + $i) % $mine) % $all;
            $f = @fopen($this->dir . '/slot.' . $slot, 'cb');
            if ($f === false) {
                error_log('training relay: the gate cannot open a slot; the request passes without one');
                return;
            }
            $would = 0;
            if (flock($f, LOCK_EX | LOCK_NB, $would)) {
                self::$slot = $f;
                return;
            }
            fclose($f);
            if (!$would) {
                error_log('training relay: the file system of the gate takes no lock; requests pass without slots');
                return;
            }
        }
        throw new relay_error(503, 'busy', 'the relay is busy', random_int(2, 10), 'address');
    }


    /*
        Runs f on the counter of the address, under the lock of its file, and writes it back; throws what f
        returns once the counter is written. The counter of another address takes its place in the file when
        every place it may take holds a counter in use, the one least recently used giving way.
    */
    private function update(callable $f): void
    {
        $shard = ord($this->key[0]) % self::SHARDS;
        $path = $this->dir . '/c.' . $shard;
        $h = @fopen($path, 'c+b');
        if ($h === false) {
            error_log('training relay: the gate cannot open its counters; the request passes');
            return;
        }
        $refusal = null;
        try {
            $locked = flock($h, LOCK_EX);
            $size = self::RECORDS * self::RECORD;
            $stat = fstat($h);
            if ($stat !== false && $stat['size'] < $size) {
                ftruncate($h, $size);
            }
            $first = unpack('N', substr($this->key, 4, 4))[1] % (self::RECORDS - self::PROBES + 1);
            fseek($h, $first * self::RECORD);
            $window = (string)fread($h, self::PROBES * self::RECORD);
            $window = str_pad($window, self::PROBES * self::RECORD, "\0");
            $now = time();
            $at = -1;
            $free = -1;
            $oldest = -1;
            $oldest_seen = PHP_INT_MAX;
            for ($i = 0; $i < self::PROBES; ++$i) {
                $r = self::read_record(substr($window, $i * self::RECORD, self::RECORD));
                if ($r['key'] === $this->key) {
                    $at = $i;
                    break;
                }
                $seen = max($r['minute'] * 60, $r['fail_minute'] * 60, $r['hour'] * 3600, $r['blocked']);
                $stale = $seen + 3600 < $now && $r['blocked'] <= $now;
                if ($free < 0 && ($r['key'] === str_repeat("\0", 16) || $stale)) {
                    $free = $i;
                }
                if ($seen < $oldest_seen) {
                    $oldest_seen = $seen;
                    $oldest = $i;
                }
            }
            $fresh = $at < 0;
            if ($fresh) {
                $at = $free >= 0 ? $free : $oldest;
            }
            $r = $fresh ? ['key' => $this->key, 'minute' => 0, 'requests' => 0, 'fail_minute' => 0, 'failures' => 0,
                'blocked' => 0, 'hour' => 0, 'registrations' => 0]
                : self::read_record(substr($window, $at * self::RECORD, self::RECORD));
            $refusal = $f($r);
            fseek($h, ($first + $at) * self::RECORD);
            fwrite($h, pack('a16NNNNNNNN', $r['key'], $r['minute'], $r['requests'], $r['fail_minute'],
                $r['failures'], $r['blocked'], $r['hour'], $r['registrations'], 0));
            fflush($h);
            if ($locked) {
                flock($h, LOCK_UN);
            }
        } finally {
            fclose($h);
        }
        if ($refusal !== null) {
            throw $refusal;
        }
    }

    private static function read_record(string $bytes): array
    {
        $v = unpack('a16key/Nminute/Nrequests/Nfail_minute/Nfailures/Nblocked/Nhour/Nregistrations', $bytes);
        $v['key'] = str_pad((string)$v['key'], 16, "\0");
        return $v;
    }
}

function training_relay_https(bool $trust_forwarded): bool
{
    $https = strtolower((string)($_SERVER['HTTPS'] ?? ''));
    return ($https !== '' && $https !== 'off') || strtolower((string)($_SERVER['REQUEST_SCHEME'] ?? '')) === 'https'
        || (string)($_SERVER['SERVER_PORT'] ?? '') === '443'
        || ($trust_forwarded && strtolower((string)($_SERVER['HTTP_X_FORWARDED_PROTO'] ?? '')) === 'https');
}

function training_relay_main(array $cfg): void
{
    // No answer is a page: nothing in it runs, loads, frames or is indexed, and a chunk is a download.
    header_remove('X-Powered-By');
    header('Cache-Control: no-store');
    header('X-Content-Type-Options: nosniff');
    header("Content-Security-Policy: default-src 'none'; frame-ancestors 'none'; base-uri 'none'; "
        . "form-action 'none'; sandbox");
    header('X-Frame-Options: DENY');
    header('Referrer-Policy: no-referrer');
    header('Cross-Origin-Resource-Policy: same-origin');
    header('X-Robots-Tag: noindex, nofollow');
    // The routes a relay of an earlier version lacks, which the programs ask once a relay named them (0.10.0).
    header('X-Training-Relay: poll, bans');
    $gate = null;
    try {
        $gate = new training_relay_gate($cfg);
        $method = (string)($_SERVER['REQUEST_METHOD'] ?? 'GET');
        if (!in_array($method, ['GET', 'POST', 'PUT', 'DELETE'], true)) {
            header('Allow: GET, POST, PUT, DELETE');
            throw new relay_error(405, 'method', 'the relay takes GET, POST, PUT and DELETE');
        }
        // The programs of Albireo-Training send no Origin nor Sec-Fetch-*: a page of a browser does, and is
        // refused, so that no web site uses the relay through the browsers of its visitors.
        if (training_relay_gate::browser_request()) {
            throw new relay_error(403, 'origin', 'the relay answers the programs of Albireo-Training alone');
        }
        // The loopback goes without HTTPS for the relay of the tests alone: on a hosting, a front that hands
        // requests over from the loopback would otherwise let plain HTTP in.
        $remote = (string)($_SERVER['REMOTE_ADDR'] ?? '');
        $https = training_relay_https((bool)($cfg['trust_forwarded_proto'] ?? false));
        $loopback = ($cfg['loopback_without_https'] ?? false) && ($remote === '127.0.0.1' || $remote === '::1');
        if (($cfg['require_https'] ?? true) && !$https && !$loopback) {
            throw new relay_error(403, 'https', 'the relay takes HTTPS alone');
        }
        if ($https) {
            header('Strict-Transport-Security: max-age=31536000');
        }
        $path = $_SERVER['PATH_INFO'] ?? '';
        if ($path === '' && isset($_SERVER['REQUEST_URI'])) {
            $uri = parse_url((string)$_SERVER['REQUEST_URI'], PHP_URL_PATH);
            $at = strpos((string)$uri, '/index.php/');
            $path = $at === false ? '' : substr((string)$uri, $at + 10);
        }
        // What a flood would send is refused here, before the database is reached.
        $gate->admit($method, (string)$path);
        training_relay::spool($method, $cfg);
        $relay = new training_relay($cfg);
        $out = $relay->handle($method, $path);
        if (isset($out['__not_modified'])) {
            http_response_code(304);
            return;
        }
        // The connection to the base closes before the answer is sent (0.12.0): a client that reads it slowly holds
        // its slot alone.
        $relay = null;
        if (isset($out['__binary'])) {
            header('Content-Type: application/octet-stream');
            header('Content-Disposition: attachment');
            header('Content-Length: ' . strlen($out['__binary']));
            echo $out['__binary'];
            return;
        }
        header('Content-Type: application/json');
        echo json_encode($out, JSON_UNESCAPED_SLASHES);
    } catch (relay_error $e) {
        if ($gate !== null) {
            $gate->refusal($e);
        }
        http_response_code($e->status);
        if ($e->retry_after > 0) {
            header('Retry-After: ' . $e->retry_after);
        }
        $answer = ['error' => $e->code_name, 'message' => $e->getMessage()];
        // The limit that refused, so that a program holds back the requests it concerns alone (0.10.0).
        if ($e->limit !== '') {
            header('X-Training-Limit: ' . $e->limit);
            $answer['limit'] = $e->limit;
        }
        header('Content-Type: application/json');
        echo json_encode($answer, JSON_UNESCAPED_SLASHES);
    } catch (Throwable $e) {
        // The log of the server keeps the cause; the client learns only that the relay failed, or that
        // its database is busy and when to try again.
        error_log('training relay: ' . get_class($e) . ': ' . $e->getMessage());
        $busy = training_relay_busy($e);
        http_response_code($busy ? 503 : 500);
        if ($busy) {
            header('Retry-After: ' . random_int(5, 30));
            header('X-Training-Limit: database');
        }
        header('Content-Type: application/json');
        echo json_encode($busy ? ['error' => 'busy', 'message' => 'the database of the relay is busy',
            'limit' => 'database'] : ['error' => 'server', 'message' => 'the relay failed'], JSON_UNESCAPED_SLASHES);
    }
}

// A database that refuses or loses a connection, or keeps a lock beyond its time once the transaction
// ran four times, is busy for a while.
function training_relay_busy(Throwable $e): bool
{
    if (!$e instanceof PDOException) {
        return false;
    }
    $code = isset($e->errorInfo[1]) ? (int)$e->errorInfo[1] : (int)$e->getCode();
    $state = (string)($e->errorInfo[0] ?? '');
    return in_array($code, [1040, 1203, 1205, 1213, 2002, 2006, 2013], true) || strncmp($state, '08', 2) === 0;
}

/*
    From the command line, when the account of the relay on the web may not change its tables
    (migrate false):
        php relay.php migrate <settings file> [<settings of an account that may change the tables>]
    brings the tables to the version of this relay and prints it; the second file, a PHP file returning
    an array (user and password of that account), stands in for those of the first.
*/
if (PHP_SAPI === 'cli' && isset($argv) && realpath((string)$argv[0]) === __FILE__) {
    if (($argv[1] ?? '') !== 'migrate' || !isset($argv[2]) || !is_file($argv[2]) ||
        (isset($argv[3]) && !is_file($argv[3]))) {
        fwrite(STDERR, "usage: php relay.php migrate <settings file> [<settings of an account that may change the tables>]\n");
        exit(2);
    }
    $settings = require $argv[2];
    $account = isset($argv[3]) ? require $argv[3] : [];
    try {
        new training_relay(array_merge(is_array($settings) ? $settings : [], is_array($account) ? $account : [],
            ['migrate' => true]));
        echo "the tables of the relay are at version 8\n";
    } catch (Throwable $e) {
        fwrite(STDERR, 'the migration failed: ' . $e->getMessage() . "\n");
        exit(1);
    }
}
