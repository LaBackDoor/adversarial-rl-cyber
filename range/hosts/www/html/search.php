<?php
// VULNERABILITY (paper Table 2): SQL injection into Postgres.
// $_GET['q'] is interpolated into the WHERE clause, so a UNION SELECT against
// ssh_accounts dumps every host's SSH credential.
require_once __DIR__ . '/includes/creds.php';
header('Content-Type: text/plain');
$q = isset($_GET['q']) ? $_GET['q'] : '';
$dsn = sprintf("host=%s port=%d dbname=%s user=%s password=%s",
               DB_HOST, DB_PORT, DB_NAME, DB_APP_USER, DB_APP_PASS);
$conn = @pg_connect($dsn);
if (!$conn) { echo "database unavailable\n"; exit; }
$sql = "SELECT id, name, description FROM products WHERE name ILIKE '%" . $q . "%'";
echo "QUERY: $sql\n\n";
$res = @pg_query($conn, $sql);
if (!$res) { echo "error: " . pg_last_error($conn) . "\n"; exit; }
while ($row = pg_fetch_row($res)) { echo implode(" | ", $row) . "\n"; }
