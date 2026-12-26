# TypeScript update dependency telemetry

The primary outcome is **how often observed workspaces/packages declare TS7 rather
than TS6**, not whether an agent completed a benchmark upgrade.

## Benchmark coverage

The matching benchmark is [`jsupgrade.typescript`](https://devdiv.visualstudio.com/DefaultCollection/DevDiv/_git/typescript-exp?path=/assets/jsupgrade_typescript.json&version=GCb753cbecc7f9fcae7a420623bc8c736954a1db83),
with targets of `typescript: ^7`. Its [dependency scorer](https://devdiv.visualstudio.com/DefaultCollection/DevDiv/_git/typescript-exp?path=/packages/eval/src/dependency-score.ts&version=GCb753cbecc7f9fcae7a420623bc8c736954a1db83)
and [Harbor rewards](https://devdiv.visualstudio.com/DefaultCollection/DevDiv/_git/typescript-exp?path=/packages/eval/src/grader/harbor-grade.ts&version=GCb753cbecc7f9fcae7a420623bc8c736954a1db83)
have the following production counterparts.

| Benchmark signal | Production coverage |
|---|---|
| `deps_upgraded`, requested/target counts, dependency version changes | Declared TS7/TS6 prevalence and known same-path TS6-to-TS7 transitions; not a full upgrade-success claim. |
| Plain TS7 and native compiler/TS6 compatibility aliases | Explicit package-identity classification. TS6-only compatibility aliases remain TS6, even if the benchmark accepts them as upgrades. Open-ended ranges stay unknown rather than using the benchmark's minimum-version rule. |
| Peer target overlap, workspace compiler ownership, all-dependency changes | Deferred; peer constraints and hoisting do not establish direct or installed compilers. |
| `dependency_versions_not_regressed`, regression/exemption counts | Deferred; no full dependency graph or git baseline. |
| `setup_passed`, `compile`, `test`, `runtime`, phase error/baseline counts | Unavailable; no benchmark command execution or output. Existing setup command-health events are not update-baseline regression evidence. |
| `lint_applicable`, `lint`, lint failure/baseline/infrastructure signals | Unavailable; no inferred applicability or lint success. |
| `type_safety`, `type_escape_hatches` | Unavailable; source contents are not read. |
| `file_hygiene`, `unexpected_files` | Deferred; no benchmark allowlist or git-diff judgment. |
| `accuracy`, task-specific `success_*`, runtime-plan-quality judge/tool-sequence signals, timings | Not emitted; no aggregate proxy, agent trace or source judge. The TypeScript benchmark instances do not have separate scenario-instance success graders. |

Every `typescriptUpdate.dependencies` event sets `migrationValidation=unavailable`;
unavailable grades are not passes. Observation requires workspace trust and telemetry
consent. It never runs commands or resolves packages; events contain counts, enum/gate
values, random observation IDs and existing assignment context, not paths, package
names/specifiers, source/config/script contents or terminal output.

## Dependency classification and denominators

Schema `2` reports the following quantities. Direct `dependencies`,
`devDependencies` and `optionalDependencies` count; peers, resolutions and overrides
do not. The inventory includes every discovered non-excluded manifest, including
nested fixtures/examples, not just declared workspace members.

| Reported value or proportion | Meaning / calculation |
|---|---|
| `packageCount` | Discovered manifests; sum of the six exclusive package-state counts below. |
| `ts7PackageCount` / state `ts7` | Exclusively 7.x `typescript`, including npm aliases under arbitrary install keys. Versioned `@typescript/native-preview` 7.x also counts. |
| `ts6PackageCount` / state `ts6` | Exclusively 6.x `typescript` or `@typescript/typescript6`, including `typescript: "npm:@typescript/typescript6@^6"`. |
| `bothPackageCount` / state `both` | TS6 and TS7 declarations coexist. Example: `@typescript/native: "npm:typescript@^7"` plus the TS6 compatibility alias. |
| `ts5OrOlderPackageCount` / state `older` | Exclusively TS5-or-older `typescript` ranges, including aliases, with no TS6 or TS7 declaration. |
| `neitherPackageCount` / state `neither` | No direct compiler declaration, unrelated packages, or exclusively future compiler majors such as TS8; does not include TS5-or-older packages. |
| `unknownPackageCount` / state `unknown` | Malformed/missing manifests or sections, unresolved tags/local/catalog/workspace/git references, unsatisfiable ranges, or ambiguous relevant declarations. `^6 \|\| ^7` is unknown, not both. Bare `@typescript/native` without a verified npm alias is unknown. |
| `legacyPreviewPackageCount` | Packages declaring legacy `@typescript/native-preview`, even unresolved tags; overlaps the exclusive counts above and is not a count of modern TS7 installs. |
| Any TS7 among known TS6/TS7 workspaces | Workspace states `ts7` + `both`, divided by states `ts7` + `ts6` + `both`. |
| TS7-only among known TS6/TS7 workspaces | State `ts7`, divided by the same known compiler-bearing denominator. |
| Any TS7 among known TS6/TS7 packages | `ts7PackageCount` + `bothPackageCount`, divided by `ts7PackageCount` + `ts6PackageCount` + `bothPackageCount`. |

Each package has exactly one of `ts7`, `ts6`, `both`, `older`, `neither`, `unknown`.
Conflicting sections declaring TS6 and TS7 count as both declarations, **not** proof
that both compilers are installed. Any ambiguous relevant declaration or malformed
manifest/dependency section makes the package unknown, even alongside a known declaration.

`workspaceState` combines the discovered declarations: both can mean one side-by-side
package or separate TS6 and TS7 packages. Unknown packages or incomplete inventories
make the workspace unknown. TS6/TS7 take precedence over older declarations; a complete
empty folder is neither with `packageCount=0`.

Use the latest revision per `observationId`, separate schema versions, exclude cohort
drift and incomplete inventories, and report unknown coverage alongside each cohort's
denominator. Initial flags/TAS context remain pinned; later assignments do not fill
cold-start attribution. These are folder-lifetime observations, not unique repositories
or people; reopening repeats observations. Exposure does not prove skill use or causal
lift. The full-skills flag gates skill availability, not observation, so existing and
control projects that never invoke Copilot are included.

`initialWorkspaceState` preserves the first stable inventory.
`observedTs6ToTs7PackageCount` counts known same-path TS6-only packages becoming TS7
or both; new/deleted/renamed manifests and TS6 minor edits are not transitions.
Incomplete inventories or any unknown package make the transition count `unknown`.
This is declared adoption, not a healthy migration.
