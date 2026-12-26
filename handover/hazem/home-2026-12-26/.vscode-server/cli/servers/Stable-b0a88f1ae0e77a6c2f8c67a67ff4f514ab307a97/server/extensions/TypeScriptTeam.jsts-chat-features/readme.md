# JavaScript/TypeScript Chat Features

Skills that teach Copilot Agent Mode how to handle common JavaScript and TypeScript tasks.

## Skills

 * **TypeScript Setup** (`typescript-setup`): create a modern `tsconfig.json` for a new project.
 * **TypeScript Update** (`typescript-update`): upgrade to newer TypeScript versions, up to and including TypeScript 7.0.
 * **TypeScript Build References** (`typescript-build-references`): set up project references, incremental builds, and isolated declarations.
 * **TypeScript Publish Types** (`typescript-publish-types`): publish declarations that consumers can actually resolve.
 * **TypeScript Strict** (`typescript-strict`): enable strict mode and fix the resulting errors without weakening types.

## Settings

All skills are controlled by `jsts-chat-features.skills.enabled` (on by default).
TypeScript Update can also be turned off with `jsts-chat-features.skills.typescriptUpdate.enabled`.
Build References, Publish Types, and Strict are experimental and off by default; turn them on with
`jsts-chat-features.skills.typescriptBuildReferences.enabled`,
`jsts-chat-features.skills.typescriptPublishTypes.enabled`, and
`jsts-chat-features.skills.typescriptStrict.enabled`.

To stop this extension from requesting experiment assignments, set `chat.disableAIFeatures`
to `true` or `workbench.enableExperiments` to `false`. Requests also require VS Code telemetry
to be enabled.
