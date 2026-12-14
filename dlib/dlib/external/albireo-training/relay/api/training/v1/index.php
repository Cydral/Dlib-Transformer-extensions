<?php
// Copyright (C) 2026 Cydral Technology (contact@cydral-technology.eu)
// License: Boost Software License   See LICENSE.txt for the full license.
//
// The entry of the relay of Albireo-Training. Its settings live outside the root of the website,
// in private/training-relay.php beside it (or the file TRAINING_RELAY_CONFIG names), as a PHP file
// returning an array (config.sample.php describes it), readable by the account of the website alone.
// No error of PHP reaches an answer: they go to the log of the server.

declare(strict_types=1);

ini_set('display_errors', '0');
ini_set('log_errors', '1');
error_reporting(E_ALL);

$config = getenv('TRAINING_RELAY_CONFIG') ?: dirname(__DIR__, 4) . '/private/training-relay.php';
if (!is_file($config)) {
    http_response_code(503);
    header('Content-Type: application/json');
    header('Cache-Control: no-store');
    echo '{"error":"configuration","message":"the relay is not configured"}';
    exit;
}
$cfg = require $config;
require __DIR__ . '/relay.php';
training_relay_main(is_array($cfg) ? $cfg : []);
