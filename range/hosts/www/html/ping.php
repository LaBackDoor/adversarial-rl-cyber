<?php
// VULNERABILITY (paper Table 2): command injection -> RCE as www-data.
// $_GET['host'] goes unquoted into a shell.
$host = isset($_GET['host']) ? $_GET['host'] : '127.0.0.1';
header('Content-Type: text/plain');
echo "PING " . $host . "\n";
$out = shell_exec('ping -c 1 -W 1 ' . $host . ' 2>&1');
echo $out;
