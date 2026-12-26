# Non-core TypeScript skills and telemetry

Version 0.0.8 packages the following skills from
[`microsoft/typescript-skills` at 23092049](https://github.com/microsoft/typescript-skills/tree/23092049dbed25b1db0905b9ee4762ac7877e652/plugins/typescript/skills),
without content changes, including `typescript-publish-types/consumer-check.md`.

| Skill | Individual setting (default `false`) |
| --- | --- |
| `typescript-build-references` | `jsts-chat-features.skills.typescriptBuildReferences.enabled` |
| `typescript-publish-types` | `jsts-chat-features.skills.typescriptPublishTypes.enabled` |
| `typescript-strict` | `jsts-chat-features.skills.typescriptStrict.enabled` |

Each skill requires **both** its own setting and the global
`jsts-chat-features.skills.enabled` setting. Individual settings are window-scoped,
tagged `onExp`, and default off. Enabling one does not enable another.
No settings are rewritten.

## Grader coverage

| Skill | Grader | Production property | Adaptation / gap |
| --- | --- | --- | --- |
| Build references | `library_project_graph` | **Not emitted** | why not: Requires pinned library scope and compiler parsing for ownership, dependency edges, cycles, and input membership. |
| Build references | `original_library_inputs_preserved` | **Not emitted** | why not: No pinned inputs, source-content scan, or Git baseline. |
| Build references | `declaration_options_enabled` | `declaration_options_enabled` | &bull; Candidates: referenced configs or effective `composite: true`, not solution configs alone.<br>&bull; Require composite; incremental/declaration not disabled; noEmit/noCheck off.<br>&bull; No candidates: not applicable.<br>&bull; Configuration predicate, not benchmark project-owner selection. |
| Build references | `isolated_declarations_enabled` | `isolated_declarations_enabled` | &bull; All candidates above enable effective isolatedDeclarations; none: not applicable.<br>&bull; Does not apply the benchmark's pre-5.5 compiler exemption; not a migration grade. |
| Build references | `build_mode_wired` | `build_mode_wired` | &bull; Follows root build/compile/typecheck/types:check/tsc scripts and same-manifest npm/pnpm/yarn delegation to bare tsc/vue-tsc -b/--build.<br>&bull; Requires a build-mode entry and no unknown entries.<br>&bull; Shell sequences, task runners, cycles, arguments, and extra options: unknown.<br>&bull; Static wiring only, not a successful build or valid graph. |
| Publish types | `package_manifest_changed` | `package_manifest_changed` | &bull; Any readable same-path manifest changed since the initial folder snapshot.<br>&bull; Initially unchanged: failed; no comparable manifests: not applicable.<br>&bull; Incomplete/invalid baseline: unknown, never backfilled. |
| Publish types | `all_public_entries_have_declaration_routes` | `declarationRouteCount` | &bull; Counts nonempty top-level types/typings and exports types/types@... targets.<br>&bull; Also counts direct exports ending in .d.ts/.d.mts/.d.cts.<br>&bull; Exports fallback positions count separately; each typesVersions version/entry mapping with nonempty string targets counts once.<br>&bull; Metadata only; no resolution or complete-coverage check. |
| Publish types | `all_public_entries_have_declaration_routes` | `declarationRoutePackageCount` | Number of discovered readable manifests with at least one such route. |
| Publish types | `all_public_entries_have_declaration_routes` | `declarationRouteStatus` | &bull; Readable snapshot and supported shapes: complete; otherwise unknown, with potentially partial counts.<br>&bull; Depth limit: 40. Not semantic validity or route resolution. |
| Publish types | `all_public_entries_have_declaration_routes` | `addedDeclarationRouteCount` | &bull; New route positions since the initial snapshot, including new manifests.<br>&bull; Initially zero; replacing a target is not an addition.<br>&bull; Unavailable initial/current evidence: unknown, never backfilled. |
| Publish types | `declarations_are_in_packed_package` | **Not emitted** | why not: No pack/install, archive extraction, or generated-output inspection. |
| Publish types | `external_typescript_consumer_resolves` | **Not emitted** | why not: No consumer program, installed dependencies, or compiler diagnostics. A successful build is not a consumer check. |
| Strict | `strict_enabled_without_opt_outs` | `strict_enabled_without_opt_outs` | &bull; Every discovered config enables effective strict, with no false opt-outs among the grader's nine flags and noCheck disabled.<br>&bull; Includes conventional configs and reference targets, including tests/bases, not benchmark-selected configs.<br>&bull; Adoption predicate, not compiler validation. |
| Strict | `original_typescript_inputs_preserved` | **Not emitted** | why not: No pinned input set, compiler-based input expansion, or source comparison. |
| All three | Repository-health verifier / runtime checks | &bull; `health_setup`<br>&bull; `health_build`<br>&bull; `health_lint`<br>&bull; `health_test` | &bull; Reuses setup's command selection and observed terminal/task exits.<br>&bull; Includes existing projects and control workspaces.<br>&bull; Command-outcome approximation, not full verification or baseline/final regression evidence. |
| All three | LLM / RewardKit criteria | **Not emitted** | why not: No source/diff/output is sent to an LLM grader; no judging runs. |
