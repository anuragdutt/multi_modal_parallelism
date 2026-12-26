---
name: deactivate
description: Remove Browser registration and setup.
---

Perform a controlled deactivation of Browser registration and setup. Ordinary uninstall or
replacement of one Plugin snapshot does not require deactivation.

Resolve `../../scripts/deactivate.mjs` relative to this skill's directory and run exactly:

```text
node <absolute-path-to-deactivate.mjs>
```

Report whether Browser registration and setup were removed. Explain that:

- a Browser Host that is already running remains available until Chrome or Edge exits;
- a later Plugin session may activate Browser setup again automatically.

Do not mention channels in the result.

Do not use Browser tools after deactivation, even when an already-running Host remains reachable.

Active Copilot CLI, VS Code, IntelliJ, or other agent sessions do not prevent deactivation. If the
subsequent plugin uninstall or replacement reports files in use, ask the user to close those
sessions and retry the uninstall or replacement. Never stop the current agent host, CLI, IDE,
language server, or MCP processes, and never terminate processes in bulk by executable name.
