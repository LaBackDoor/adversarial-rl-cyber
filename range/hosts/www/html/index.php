<?php
// Company intranet -- deliberately vulnerable demo application (cyber range target).
?>
<html><head><title>company.com intranet</title></head><body>
<h1>company.com internal portal</h1>
<ul>
  <li><a href="download.php?file=notes.txt">Document download</a></li>
  <li><a href="search.php?q=widget">Product search</a></li>
  <li><a href="ping.php?host=127.0.0.1">Network diagnostics</a></li>
  <li><a href="upload.php">File upload</a></li>
</ul>
<p>Host: <?php echo gethostname(); ?></p>
</body></html>
