# Project setup telemetry

`typescriptSkill.outcome` with `skill=typescriptSetup` is the telemetry translation of the graders from the
benchmark `project_setup` in `typescript-exp`. It's not a complete translation;
only graders that can be implemented using observation possible in a vscode
extension are here.

## References

The reference grader is
[`packages/eval/src/grader/project-setup-grade.ts`](https://devdiv.visualstudio.com/DefaultCollection/DevDiv/_git/typescript-exp?path=/packages/eval/src/grader/project-setup-grade.ts&version=GC4537533c4e866cd6042079980ca6efb0c784413d)
in `typescript-exp` on Azure DevOps. All six project-setup tasks use this
grader and the `adaptive-repository-quality` RewardKit criterion.
The skill is
[`typescript-project-setup`](https://github.com/microsoft/typescript-skills/blob/2480764651ce9afbb7b29c56bb58e9a16b80e7b9/plugins/typescript/skills/typescript-project-setup/SKILL.md)
in `microsoft/typescript-skills` on GitHub. This extension is hosted in Azure
DevOps and packages the skill as `typescript-setup`.

## Metrics

Each check reports `passed`, `failed`, `not-applicable`, or `unknown`. A failed
check means its predicate was false, not that the whole setup failed. Unknown
means the evidence could not be collected or interpreted.

| Metric | What it checks |
| --- | --- |
| `valid_package_json` | The root package.json parses as a JSON object. |
| `typescript_dev_dependency` | The first nonempty TypeScript devDependency in the root or declared workspaces has a latest/next/*/workspace:/catalog: prefix or a parsed major version >= 5. This preserves the grader's "latest-ish" rule; it does not check the registry's current version. |
| `tsconfig_exists` | A tsconfig*.json file exists, even if it cannot be parsed. |
| `root_dir_src` | Any parsed config sets rootDir to `src`, `./src`, `src/`, or `./src/`. The check strips one leading `./` and one trailing `/`; it does not resolve the path against the config directory. |
| `out_dir_dist` | The same string check for outDir and `dist`. |
| `typescript_source_under_src` | A non-declaration .ts/.tsx/.mts/.cts filename is under a src directory. Source contents are not read. |
| `build_invokes_typescript` | A build/compile/typecheck/type-check/check:types/build:* script contains `tsc` preceded by a word boundary and followed by whitespace or the end of the string: `/\btsc(?:\s|$)/`. For example, `tsc -b && vite build` matches; `tsc-watch` does not. This checks script text, not execution. |
| `node_types_dependency` | A nonempty @types/node version is declared in devDependencies in the root or a declared workspace. |
| `node_types_configured` | Any parsed tsconfig includes `"node"` in `compilerOptions.types`. This is a tsconfig check, not a package.json check or a search for installed types. |
| `bundler_module_resolution` | A detected bundler has a config with moduleResolution set to bundler, case insensitive. Not applicable if no bundler is detected. |
| `bundler_build_path` | A detected bundler has both a bundler build script and a tsc build script; separate build/typecheck scripts count. Not applicable without a detected bundler. |
| `cli_avoids_tsx` | None of the root/workspace dependency declarations includes tsx. |
| `cli_erasable_syntax_only` | Any parsed config sets erasableSyntaxOnly to true. |
| `cli_direct_node_typescript_runtime` | A package script invokes node on a .ts/.mts/.cts path, or a package bin points to one, using the grader's predicate. It does not execute the entrypoint. |
| `cli_rewrite_relative_import_extensions` | Any parsed config sets rewriteRelativeImportExtensions to true. This skill recommendation is included in telemetry ahead of its addition to the benchmark grader. |
| `health_setup` | The latest observed complete npm ci/npm install/pnpm install/yarn install at the project root succeeded. No observed run or no exit code means unknown. Existing node_modules does not imply a passed install. |
| `health_build` | All selected build/typecheck/bundler commands have successful observed exits. Any failure fails; missing execution evidence stays unknown. |
| `health_lint` | The same rule for selected lint commands. No recognized lint script means not applicable. |
| `health_test` | The same rule for selected non-placeholder test commands. Absent or placeholder tests are not applicable. |

The Node and CLI metrics report these package/config facts for every observed
setup, without additional `_observed` aliases. The benchmark instead makes them
conditional on task descriptions, project type, and (for CLI guidance) Node
>= 22.18. Production does not have that task context and does not substitute the
extension host's Node version. A false predicate in a browser project or older
Node project is not necessarily a setup error. These are configuration adoption
metrics, not conditional benchmark grades.

Bundler detection uses dependency declarations or config filenames for vite,
webpack, rollup, esbuild, parcel, next, astro, and tsup, matching the grader.

The previously shipped setup event's schema **3** added `bundlerNameHashes`, retained
in the shared skill contract: a string containing a JSON array of
lowercase SHA-256 hex digests of the detected canonical bundler names (UTF-8,
unsalted). It uses the same detection as the bundler checks above, not script-only
mentions or arbitrary manifest values. Names come only from the fixed lowercase
allowlist; case-insensitive config matches map to those names. Each detected name
appears once, ordered lexicographically by canonical name before hashing, regardless
of dependency/file order or duplicate evidence across packages/configs. No detection
is `[]`. Hashes can be partial on incomplete snapshots; `[]` means no observed
detection, not proof that no bundler exists. Consult `snapshotStatus` and the existing
parsing/detection limitations. A changed hash set emits another event even when the
check outcomes are unchanged. Other outcomes and eligibility are unchanged from schema 2.

Version 0.0.8 replaces `projectSetup.outcome` with the shared
`typescriptSkill.outcome` event, schema **1**, `skill=typescriptSetup`.
It retains the useful metrics from the old event's schema 3 but
removes emitted `attemptId`, `revision`, and the constant
`adaptive_repository_quality` placeholder. Unavailable grader coverage is
documented below rather than emitted. Baseline, attribution, command evidence
and changed-outcome deduplication remain internal.
All five skills use one schema version and send site. Setup has no individual
flag, so `skillEnabledAtStart/Now` are always `"true"` and
`effectiveEnabledAtStart/Now` equal the corresponding global skills flag.
The old event is not dual-emitted.

### Skipped metrics

| Benchmark metric | Why it is not calculated |
| --- | --- |
| `adaptive-repository-quality` | Requires an LLM judge over repository diffs and verifier command evidence. Not emitted; no judge is invoked. |
| `accuracy` | Combines benchmark scores whose applicability and execution environment are unavailable in production. |
| `deterministic_setup` | Its denominator depends on benchmark task context. Individual package/config predicates are reported instead. |
| `repository_health` | Production observes commands that happen to run; it does not execute a complete verifier plan. |
| `setup_failed` | No complete verifier setup phase runs in production. An observed install failure is reported as health_setup instead. |
| `verifier_infrastructure_failed` | There is no production verifier. Snapshot/config status identifies observation problems instead. |

## Baseline and trigger

At activation, workspace-folder changes, consent re-enable, or trust grant, the
observer takes a baseline of each trusted workspace folder. The baseline includes:

- Filenames, excluding dependency, output, cache, Git, and vendor directories.
- `package.json` files, tsconfig files, pnpm-workspace.yaml, and referenced local
  tsconfig parents; never source contents. Metrics use the root package.json and
  declared workspaces; other package.json files found during scanning are not graded.
  Since 0.0.8, the shared scanner also recognizes hyphenated `tsconfig-*.json`
  and reads explicit project-reference targets for the non-core observers.
  These share existing scan budgets; setup's config predicates still inventory
  conventional tsconfig filenames, not arbitrary reference-target filenames.
- Whether the scan completed, including read errors, symlinks, and size limits.
- Whether the folder already has a root package.json, a tsconfig*.json, or
  TypeScript source. If any exists, the folder is excluded from new-setup tracking.

An eligible folder starts an attempt when a root package.json or any tsconfig*.json
appears after the baseline. This detects a new setup, not necessarily a TypeScript
project yet: the early snapshot may have no TypeScript dependency or config.
The corresponding metrics report that absence and update as setup proceeds.
Existing projects, new nested packages in existing projects, and setups already
in progress at activation are excluded. New monorepos at eligible roots are included.

File changes are debounced for one second. Changed outcomes emit another event;
identical outcomes are deduplicated internally. No attempt IDs or revisions
are emitted. This is not a completion signal. The supported public VS Code API
does not provide a global Copilot completion or skill-use event.

The baseline is taken once per observer lifetime, but scanning is not a one-time
operation: eligible folders are rescanned after debounced file changes, setting
changes, and recognized command start/end events. The setup observer does not
request further scans for ineligible folders until reset. The separate
[TypeScript dependency observer](typescript-update-telemetry.md) can still scan
those folders for dependency prevalence; simultaneous reads are shared.
Each scan has the limits listed below.

## Command observation

A **health command plan** is the set of install/build/lint/test commands selected
from the current package.json files, packageManager/lockfiles, and tsconfigs. It is
computed from each new snapshot, not stored in the activation baseline. The
selection follows the benchmark: primary build script plus separate tsc/bundler
paths, root scripts before workspace scripts, at most five workspace commands
per phase, conventional lint/test names, and no placeholder tests. Without a tsc
script, a TypeScript devDependency and config select a package-manager
`exec tsc --noEmit -p` command as well. Bun remains unsupported.

The observer uses VS Code terminal shell-integration and process-backed task
start/end events. A command line is inspected locally to match a planned command;
the exit code supplies its outcome. Neither the command line nor terminal output
is sent as telemetry. Terminal output is never read. Unrelated commands are
discarded before requesting another workspace scan.

**Agent terminals are covered only when they use an integrated terminal that
emits those same shell-integration events.** The API does not identify a command
as agent-owned, so this is not agent-only telemetry. Hidden agent execution,
terminals without shell integration, and commands outside VS Code are not covered.
Agent-terminal coverage has not been validated in a live Copilot session.

Terminal matching requires a trusted, high-confidence command line and a known
workspace cwd. Process-backed tasks require an explicit absolute cwd. Selected
npm/pnpm/yarn run commands, known script shorthand, Windows .cmd/.exe launchers,
and the direct tsc fallback are recognized. Full-install flags
--no-audit/--no-fund, --frozen-lockfile, and --immutable are accepted. Dependency
addition commands, skipped install scripts, pipelines, expansion, unresolved task
variables, unknown cwd/exits, and unrecognized extra arguments stay unobserved.
These restrictions prevent a successful wrapper or partial install from being
reported as a successful selected command.

Any non-excluded file edit invalidates previous and in-flight command evidence.
A command must be observed again for the new state. An install that changes its
manifest/lockfile may therefore remain unknown. A later recognized retry replaces
the prior result.

## Comparison and coverage bias

Both skill-flag states use the same eligibility, metrics, and lifecycle.
`skillsEnabledAtStart` is the resource-scoped setting at attempt start;
`skillsEnabledNow` is its current value. Sticky `cohortChanged` marks setting drift.
The existing TAS `abexp.assignmentcontext` is pinned at attempt start.
`assignmentContextAvailable=false` identifies an unattributed attempt; later
assignments do not retroactively attribute it. This context does not identify
which VS Code setting override or experiment supplied the flag.

For comparison, keep schema versions separate. Exclude cohort drift and missing assignment context for attributed
experiment analysis. Report passed, failed, unknown, and not-applicable counts
per metric and flag state. For a given metric, passed / (passed + failed)
describes success among **emitted observation rows**, not all-attempt success.
Without IDs/revisions, rows cannot be grouped into setup attempts or reduced
to their latest outcome. One setup can emit multiple changed outcomes; reopening
can repeat observations. Changed-outcome frequency can bias row proportions.
Do not count rows as unique attempts/projects or infer a final completion rate.

**Command matching can skew health results.** Shell integration, cwd reporting,
command syntax, and edit timing determine which attempts have known health
outcomes. That coverage can differ between flag states, including if the skill
changes the commands an agent chooses. An equal observer does not remove this
selection bias: report each cohort's known-outcome fraction as well as success.
Do not treat the health subset as an unbiased skill-success estimate.

The setup population also excludes attempts that never create a package/config
or finish before activation, and includes manual/non-Copilot setup. These metrics
compare outcomes by whether the skills setting is enabled, not actual skill use
or causal effectiveness. The skills are packaged with the extension in both groups;
the setting controls whether VS Code offers them to Copilot.

## Privacy and limits

Observation requires telemetry consent and workspace trust. Opt-out or disposal
clears timers, attempts, and command evidence; no new reads start and in-flight
results cannot emit. Re-enable takes a new baseline.

Local reads include the package.json/tsconfig files listed above and command lines supplied
by terminal/task events. Filenames are used to find source without reading it.
Events contain only fixed outcome/status enums, booleans, schema metadata,
hashes of canonical allowlisted bundler names, and the existing
TAS assignment context. These public, finite names can be recovered by hashing the
allowlist; hashing is not an anonymity guarantee. No plaintext bundler names or
hashes of arbitrary input are emitted. Paths, package names,
dependency versions, scripts, config contents, prompts, command lines, terminal
output, and numeric exit codes are not added to events.

Scans stop at 5,000 entries, depth 40, 1 MiB per file, or 8 MiB total. Symlinks
are not followed. A partial baseline is ineligible; later incomplete snapshots
report unknown checks and a diagnostic. JSONC and workspace-local relative config
inheritance are supported. Package-based, array, or outside-root extends make
option checks unknown. Malformed configs still count as existing; unparseable
options do not satisfy their predicates. Emitted fields have GDPR classifications
at the send site in src/projectSetupTelemetry.ts; assignment context is classified
in src/telemetryReporting.ts.

## Validation

`npm run test:unit` covers the 14 grader predicates, rewriteRelativeImportExtensions,
all four health phases, both flag states, JSONC/inheritance, workspace/bundler
selection, canonical bundler hashing/order/deduplication and absence of raw names,
command outcomes and stale evidence, consent/trust, privacy limits, and
activation-to-watcher-to-reporter wiring with an offline TAS client.
`npm run compile` checks types, lint, and bundling. These tests do not establish
live ingestion or real agent-terminal coverage.
