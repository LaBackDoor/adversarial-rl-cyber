<?php
// VULNERABILITY (paper Table 2): unrestricted file upload -> webshell.
// No extension, MIME or content check; the uploads/ directory executes PHP.
header('Content-Type: text/plain');
if ($_SERVER['REQUEST_METHOD'] === 'POST' && isset($_FILES['f'])) {
    $dest = '/var/www/html/uploads/' . basename($_FILES['f']['name']);
    if (move_uploaded_file($_FILES['f']['tmp_name'], $dest)) {
        echo "stored: uploads/" . basename($_FILES['f']['name']) . "\n";
    } else {
        echo "upload failed\n";
    }
    exit;
}
echo "POST a file as form field 'f' to store it under uploads/.\n";
