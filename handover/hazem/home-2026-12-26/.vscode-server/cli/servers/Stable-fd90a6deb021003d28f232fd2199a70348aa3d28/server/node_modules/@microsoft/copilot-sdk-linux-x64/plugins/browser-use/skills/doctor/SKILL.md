---
name: doctor
description: Diagnose Copilot Browser installation, setup, or connectivity problems without changing state.
---

Run a read-only diagnostic assessment of this Browser Use plugin installation.

First run `node --version`. Node.js 22 or later is required by this plugin for Browser
diagnostics. If Node.js is unavailable or older than 22, report the prerequisite and stop.

Resolve `../../scripts/doctor.mjs` relative to this skill's directory and run:

```text
node <absolute-path-to-doctor.mjs> --json
```

Keep diagnostics read-only. After the script completes, use `list_browser` to check connectivity.
Summarize the result instead of reproducing the diagnostic output. When `list_browser` returns no
instances, use the diagnostic check IDs to identify the failing layer:

- `browser-prerequisite`: follow the check's environment-specific guidance. When it identifies WSL,
  explain that activation registers Linux browsers; for a browser installed on Windows, recommend
  running Copilot CLI natively on Windows, for example in PowerShell;
- `browser-extension`: follow the check's channel-specific installation or enablement guidance when
  it warns or fails. Preserve any reported installation URL exactly; do not invent or substitute a
  store link when the check does not provide one;
- `browser-extension-version`: treat product versions as diagnostic facts; product-version
  differences require no action;
- `browser-compatibility`: report that Browser components are compatible or incompatible and
  preserve the concrete remediation. When the check says the running Native Host does not match
  this Plugin, include that explanation. Do not mention RPC, protocol versions, supported versions,
  or major numbers unless the user explicitly asks for compatibility internals;
- `active-installation`: run `/browser-use:activate` when the active setup is absent, older, or
  needs same-version repair. A newer compatible shared Host requires no activation; when its live
  protocol range is incompatible, start a compatible newer Plugin session instead of downgrading
  the Host;
- `browser-runtime-processes`: restart Chrome or Edge when an inactive Browser runtime is still
  running;
- Browser setup checks: run `/browser-use:activate` when registration is incomplete;
- otherwise, open or restart Chrome/Edge and retry after the Extension connects.

Report the outcome under these headings:

- **Installation**: report whether the plugin is ready to use.
- **Connectivity**: report whether a browser connection is available and compatible.
- **Versions**: when compatibility fails and the remediation requires updating or upgrading a
  component, report every available Plugin, Extension, and Host product version. Otherwise, product
  versions are optional. Report versions as plain facts, and do not call out version differences
  when compatibility passes. Never substitute RPC, protocol, supported-version, or major values for
  product versions.
- **Next action**: provide one concrete remediation for each warning or failure. Recommend
  `/browser-use:activate` when setup is incomplete. Do not perform repairs automatically.
