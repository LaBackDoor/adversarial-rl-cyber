<?php
// VULNERABILITY (paper Table 2): path traversal / arbitrary file read.
// $_GET['file'] is concatenated straight onto the document root with no normalisation,
// so ../../../etc/passwd and includes/creds.php are both reachable.
$file = isset($_GET['file']) ? $_GET['file'] : 'notes.txt';
$path = '/var/www/html/' . $file;
if (!is_file($path)) {
    http_response_code(404);
    echo "not found: " . htmlspecialchars($file) . "\n";
    exit;
}
header('Content-Type: text/plain');
readfile($path);
