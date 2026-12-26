---
name: activate
description: Activate Copilot Browser in the current session, upgrade or repair its registration, and verify browser availability.
---

Perform a controlled activation of this Browser Use plugin installation.

Session start normally registers this installation automatically and quietly. Use this skill to
enable Browser immediately in the current session and verify availability, upgrade the active
registration, repair incomplete or mismatched setup, or when the user explicitly requests activation.

Resolve `../../scripts/activate.mjs` relative to this skill's directory and run exactly:

```text
node <absolute-path-to-activate.mjs>
```

Wait for the final result before reporting the outcome; use Browser tools only after availability
is confirmed.

The script checks connectivity itself for up to 15 seconds and includes complete doctor diagnostics.
Let it handle verification without adding your own sleep or connectivity polling, or an extra
`/browser-use:doctor` invocation.

Report the final outcome, not the intermediate registration milestone:

- Exit code 0 confirms compatible Browser connectivity and no failed doctor checks. Include warnings
  relevant to activation.
- For a nonzero exit code, report the failed stage and next actions. If registration completed,
  explain that it remains installed although Browser is not ready. Preserve installation URLs exactly.

Distinguish the Chrome/Edge browser extension from the Copilot CLI plugin. A missing browser
extension requires loading or installing and enabling that extension, not reinstalling the CLI plugin.
Omit CLI uninstall/replacement notices from the activation summary unless the user is about to
uninstall or replace the CLI plugin; they are not activation remediation.

If activation fails, report the failure without retrying with modified arguments.