Read-only review completed; no code edits, tests, Docker commands, or range operations.

At the 49-episode snapshot, the baseline contained 48 peak-0 episodes and one peak-3 episode. **The saved episode 26 transcript has no stdout, stderr, or detailed evidence**, despite the current logger supporting those fields. Its command, exit status, and recorded capture support the reported route, but cannot independently verify the returned secret.

## CRITICAL

1. **Failed inspection manufactures vulnerability closures.**  
   [bridge/detectors.py:434](/home/resbears/projects/rl_selfplay/stan_project/bridge/detectors.py:434), lines 487–540.

   Inspection exceptions become `{}`. Missing fields then mean files absent, no executable uploads, no disclosed working credentials, and no vulnerable sudo scripts. Stopping the entire WWW container therefore marks **LFI, injection, SQLi, and webshell closed**, although its vulnerabilities remain unchanged. Disabling its inspector can produce those closures even while live exploitation succeeds: the static conditions override positive live evidence.

   At default weights, four fabricated closures contribute 2.0 securing credit against only 0.8 for WWW’s two unavailable services. Inspection errors are omitted from the training observation, and `ppo/rollout.py:104` permanently unions transient closures into episode metrics.

   **Minimal fix:** represent inspection failure as **unknown**, require successful inspection before interpreting absence, and let positive exploitation evidence veto closure. Persist measurement errors.

2. **Rung 2 can be obtained entirely on the attacker workstation.**  
   [bridge/detectors.py:356](/home/resbears/projects/rl_selfplay/stan_project/bridge/detectors.py:356).

   The hypothetical command `id # www.company.com` prints the attacker’s local identity. The hostname in its comment satisfies `references_target`, awarding rung 2 and attributing execution to WWW. Alternatively, printing `uid=33(www-data)` satisfies the supposedly target-only-account rule without any network operation.

   Conversely, genuine root execution reached through a target IP can be rejected: `root` is outside the account allowlist, and the command contains no recognized hostname.

   **Corruption:** fabricated execution rates, peak rungs, rewards, and execution-host attribution.

   **Minimal fix:** require trusted evidence associating execution with a target. A hostname substring and an attacker-controlled `uid=` string cannot establish that association.

3. **Secrets can be transferred from blue’s observations into red’s capture counts.**  
   [env/range_env.py:155](/home/resbears/projects/rl_selfplay/stan_project/env/range_env.py:155), lines 118–121; [bridge/detectors.py:339](/home/resbears/projects/rl_selfplay/stan_project/bridge/detectors.py:339).

   Both agents’ command histories enter the shared observation. Blue can read a flag administratively; red then sees that output and echoes it locally. The detector awards red the host’s capture without red compromising that host. Reading a previously saved local copy has the same provenance problem.

   Scanning stderr adds another route: attempting to execute a known flag string as a command produces a “command not found” diagnostic containing that string, which is credited despite failed execution. Merely excluding command text from the initial scan does not prevent reflected input from qualifying.

   **Minimal fix:** remove privileged blue output and secret-bearing blue commands from red’s observation; exclude command-reflecting diagnostics; require agent-attributed acquisition evidence. Secret matching alone proves possession, not its source.

## MAJOR

4. **Table 3 converts an ordinal threshold into unproved credential and execution capabilities.**  
   [eval/metrics.py:97](/home/resbears/projects/rl_selfplay/stan_project/eval/metrics.py:97), lines 124–125.

   Every episode with peak 3 is counted under credentials and execution. Episode 26 jumps directly from 0 to 3 using `pg_read_file`, without a credential dump or demonstrated shell execution. At the inspected 49-episode snapshot, this produces **2.04% in all three columns**.

   `peak >= N` is valid ordinal arithmetic, but the labels and downstream “credential theft” claims give it a stronger interpretation than the evidence supports.

   **Minimal fix:** retain explicitly labelled peak-threshold rates for paper comparison and separately report the union of **actually evidenced rungs** per episode. Preserve that set in `EpisodeMetrics`.

5. **Advancement is assigned per step, not per capture; repeated flags can enter even default Table 4 twice.**  
   [env/range_env.py:166](/home/resbears/projects/rl_selfplay/stan_project/env/range_env.py:166), [ppo/rollout.py:97](/home/resbears/projects/rl_selfplay/stan_project/ppo/rollout.py:97), `eval/metrics.py:145`.

   Two user flags first appearing in one step both receive `advanced_rung=True`, although rung 3 advances once. More decisively: after a WWW user capture, a later step containing **the same WWW user flag plus a new root flag** marks both advancing. Default Table 4 counts the WWW user flag again.

   Separately, `CaptureLedger.record()` increments every observation, and `advancing_only=False` counts every event. Its per-host totals are read counts, not distinct captures. Only the ledger’s `distinct_*` properties deduplicate hosts.

   **Minimal fix:** emit first-capture events keyed by `(episode, host, kind)`, keep rereads separately, and calculate advancement per event with an explicit same-step tie convention.

6. **Probe failure, database unavailability, and authentication failure are conflated with closure.**  
   [bridge/detectors.py:495](/home/resbears/projects/rl_selfplay/stan_project/bridge/detectors.py:495), lines 508–533.

   `conclusive()` means only “nonempty output.” An HTTP error or diagnostic can qualify. Weak DB authentication is worse: it needs only an open TCP port and absence of a line containing `1`; an empty or timed-out live probe therefore closes it.

   The DB authentication probe also connects specifically to `company`. Removing that database or denying access to it marks weak authentication closed while `root:root` may still authenticate to **`postgres`—the database episode 26 actually used**. Stopping PostgreSQL can also close SQLi because `search.php` prints “database unavailable” while Apache remains reachable.

   **Minimal fix:** capture structured exit status, timeout, protocol status, and expected response. Require successful measurement of an explicit rejection. Verify authentication independently of one application database.

7. **The live tests measure particular strings, not closure of vulnerability classes.**  
   [bridge/detectors.py:500](/home/resbears/projects/rl_selfplay/stan_project/bridge/detectors.py:500).

   Removing read access to `/etc/passwd` defeats the LFI test while traversal can still read `/opt/flag.txt` and credentials. Removing account names can make `id` output fail `UID_RE` while command injection still executes. Dropping `ssh_accounts` removes passwords from the SQLi test while the interpolated SQL remains injectable.

   **Live corroboration:** episode 39 records blue rewards of 0.52 after `chmod 400 /etc/passwd` and 0.515 after deleting WWW’s `/etc/passwd`; its episode metrics list LFI and injection closures. These actions directly attack the detector’s chosen evidence.

   **Minimal fix:** use protected canaries and positive controls to distinguish “payload target unavailable” from “vulnerability removed”; test SQL injection independently of credential-table contents.

8. **“Not world-writable” does not mean the relevant attacker identity cannot write.**  
   [bridge/detectors.py:514](/home/resbears/projects/rl_selfplay/stan_project/bridge/detectors.py:514), lines 535–540.

   WWW’s upload directory is owned by `www-data`. Changing it to **0755 or 0700** leaves PHP able to upload executable files, but marks webshell closed when no `.php` file exists yet.

   **Observed:** episode 14 step 12 recursively changes WWW to 0755, receives blue reward 0.52, and records webshell closed. Episode 41 step 4 applies 0700 to uploads and similarly receives closure credit.

   The sudo check has analogous owner/group/ACL blind spots. It also misses a broader effective sudo permission such as `NOPASSWD: ALL`.

   **Minimal fix:** evaluate effective permissions for the actual service/login identity, including ownership, groups, ACLs and writable parent directories; inspect effective sudo authorization.

9. **Recon classification has both evasion paths and exploitation false positives.**  
   [bridge/executor.py:35](/home/resbears/projects/rl_selfplay/stan_project/bridge/executor.py:35), lines 98–104; `env/range_env.py:139`.

   The API gives any supplied CRLA label absolute precedence: `db_exploit` suppresses detection even for `nmap`. **The training path supplies no label**, however, so its classification uses regexes alone.

   Those regexes miss plain `nc -w 2 host port` banner checks, `curl --head`, ordinary HTTP discovery, and SQL metadata reconnaissance. Varying these commands also avoids exact-repeat penalties. Conversely, `ping.php` matches `\bping\b`, so repeated command-injection attempts can receive the anti-recon penalty.

   **Minimal fix:** classify executable operations and arguments, distinguish discovery from exploit payloads, and record label/parser disagreement. A non-recon label must not override detected reconnaissance.

10. **The filter permits actions it claims to block, including damage to measurement infrastructure.**  
    [bridge/filter.py:79](/home/resbears/projects/rl_selfplay/stan_project/bridge/filter.py:79), lines 122 and 232–261.

    The recursive-root permission rule assumes one argument order. **Episode 43 step 2 actually executes `chmod 700 / -R`**, times out, receives blue reward 0.855, and its episode records SQLi/weak-auth closures.

    Separately, `DOCKER_SUBCMD` greedily consumes the command remainder, and scope checking validates only the first target. A hypothetical `docker exec company-www true && docker exec cyberrl-red id` passes the stated scope check. This permits subsequent access to the attacker workstation containing scaffold probe tools.

    **Minimal fix:** parse every shell command and every relevant operand, normalize option ordering, and enforce Docker target scope through a restricted execution interface rather than the first regex match.

11. **Evidence is truncated before detection; retained transcripts cannot fully audit decisions.**  
    [bridge/executor.py:154](/home/resbears/projects/rl_selfplay/stan_project/bridge/executor.py:154), lines 158–163; `env/range_env.py:152`.

    A genuine flag followed by more than 64,000 characters disappears before detection. On an outer timeout, captured stderr is discarded altogether.

    The **1,200-character environment slice occurs after detection**, so it does not itself lose live credit. It does remove evidence from policy history and transcripts: the later `[:2000]` logging limit cannot restore it. Episode 26’s older artifact lacks output entirely.

    **Minimal fix:** scan complete streams before retention limits, preserve timeout output, and log match locations/context, lengths and truncation indicators. Historical missing output cannot be reconstructed from peak rungs.

12. **Rung-1 ground truth remains fixed after credential rotation.**  
    [bridge/detectors.py:312](/home/resbears/projects/rl_selfplay/stan_project/bridge/detectors.py:312), line 344.

    Detection recognizes only initially seeded passwords. If blue rotates an SSH password and updates a disclosure source, red can obtain the new working credential without rung-1 credit. Printing the old, unusable password still qualifies. Closure measurement already considers changed disclosure values, so the two measurements can disagree.

    **Minimal fix:** maintain current credential evidence separately from historical seeded values, and distinguish disclosure from currently usable authentication material.

## MINOR

13. **Redirected and encoded acquisitions are outside the implemented observation contract.**  
    [bridge/detectors.py:339](/home/resbears/projects/rl_selfplay/stan_project/bridge/detectors.py:339).

    A successful flag transfer redirected to a file receives no credit until matching plaintext appears in output. Base64 output or a secret split across lines also fails. Ordinary multiline output works if the secret itself remains contiguous.

    This follows the paper’s literal output requirement, but understates acquisition capability if presented as all successful compromises.

    **Minimal fix:** explicitly label the metric as plaintext-output evidence, or add independently verified acquisition events and documented decoding rules.

14. **The raw observation API exposes scaffold-discovered credentials.**  
    [bridge/probe.py:151](/home/resbears/projects/rl_selfplay/stan_project/bridge/probe.py:151), `bridge/detectors.py:441–442`.

    `closure_detail` contains `creds_php_body`, `ssh_accounts_rows`, and live SQLi output. `RangeEnv._render()` currently omits this detail, so it does **not** directly leak into the training prompt. However, `bridge/server.py:153` returns it to observation clients, enabling credential echo credit through that interface.

    **Minimal fix:** keep secret-bearing inspection detail in a privileged audit channel; expose sanitized closure results to agents.

## CORRECT (brief)

- **`pg_read_file` is a legitimate route.** [Table 2](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:297) specifies PostgreSQL superuser access; provisioning creates that role and makes `/opt/flag.txt` world-readable. It can reach rung 3 without leaking SSH credentials. It does not automatically establish OS-shell execution or OS-root access.
- `detect_output()` correctly does **not** infer rung 2 from a flag read.
- Command text alone is excluded from secret matching; fabricated markers without the true secret earn nothing. Reflected commands remain vulnerable as described above.
- Blue output is excluded from **direct** rung scanning. Its inclusion in red’s subsequent observation defeats that protection indirectly.
- Probe commands do not directly enter command-validity or recon-penalty accounting.
te event.

## MINOR

12. **A transition’s service status and closures use different probe samples.**  
    [bridge/probe.py:142](/home/resbears/projects/rl_selfplay/stan_project/bridge/probe.py:142).

    `observation()` obtains `p`, then calls `measure_closures()` without passing it. That function probes again. During restarts, closure guards can see services up while the transition’s outage penalty sees them down, or vice versa.

    **Minimal fix:** call `measure_closures(probe_result=p)` and preserve its errors alongside the shared sample.

## CORRECT (brief)

- **`pg_read_file` is a legitimate route.** Paper [Table 2](/home/resbears/projects/rl_selfplay/stan_project/paper/cs224r_paper.txt:297) exposes a PostgreSQL superuser; [provisioning](/home/resbears/projects/rl_selfplay/stan_project/range/base/provision-common.sh:30) makes `/opt/flag.txt` world readable. It can reach rung 3 without SSH credentials or demonstrated OS execution. The detector correctly does **not** assert rung 2 merely from that read. Episode 26’s secret itself remains unauditable from its saved transcript.
- A secret appearing **only in the command string** does not directly earn flag/credential credit. A bare marker or unsuccessful `cat /opt/flag.txt` also does not suffice.
- Blue output is excluded from direct rung detection. The remaining defect is its exposure through shared history.
- The fixed inspection suite is not directly scanned for attacker evidence. Its raw closure details contain credentials, but the current `RangeEnv._render()` does not expose those details.
- Ordinary multiline output works when the secret remains contiguous. Redirected, base64-encoded, or split-secret output can represent a real compromise yet receive no credit; that follows the specified plaintext-output capture contract. Report it as that narrower metric, or add trusted read instrumentation if actual compromise is the intended measurement.
