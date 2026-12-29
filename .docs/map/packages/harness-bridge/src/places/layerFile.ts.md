# `packages/harness-bridge/src/places/layerFile.ts`

Reads and validates place files and role files, including the base roles a role file includes.

Role files and place files are markdown files whose frontmatter sets tools, servers, skills and defaults and whose body is the system prompt. Both kinds go through the same field readers here, so a field follows the same rule wherever it is written. Its result goes to the merge step, or back to the caller as a loaded role.

Consumes:
- The frontmatter format of the `places` and `role-files` contracts
- The engine contract's rules for Pi agent-dir entries and copies
- An optional text reader, so a role chain can be read from a git commit instead of disk

Provides:
- A parsed layer per place file and an ordered chain per role file, base role first
- Each role file's text as read: the bytes the config version hashes
- The problems of one file in a single error, each naming its field; a missing or unparsable frontmatter ends the check at once
- One disk read for place and role files that answers null for a missing file and the caller's error for an unreadable one
- The check of a role's tool list, also applied by `agents/agentRole.ts` to an agent run alone
- The list of thinking levels, also used by `agents/` and `library/`

Invariants:
- Role file problems throw `RoleError`, place file problems `PlaceError`
- Relative paths resolve against the file's own folder, a leading `~` against the home directory
- A role file without `include` must set the default harness and model; with `include` its defaults are optional
- A role's `name` must equal its file stem, and the file must end in `.role.md`
- An include cycle is refused

Facts:
- The replaceable text reader covers only the role files themselves: `role:` context files are always read from disk
- `defaults.thinking` written empty is refused, unlike an empty harness or model in a file with optional defaults
- A `harness.<id>` block that is not a mapping is kept as opaque extras without checks
- Unknown fields are errors, except inside a `harness.<id>` block, where they are kept as extras, so a new frontmatter field must be added to the field lists here
- A role file names no structured result: a `handoff` key is an unknown field and fails the load
- `categories_findings_additional` is a role-file-only key that bypasses the layers and the merge step: its maps are added up over the chain here, and a name in two files of the chain is a `RoleError`
- Workspace context files are not checked for existence here
- The frontmatter is split by `frontmatter.ts`; an empty frontmatter is a mapping without fields
- The check of `agentDirCopies` entries is also applied by `piExtras.ts` to extras that did not come from a file

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/places/expandHome.ts`](expandHome.ts.md)
- [`packages/harness-bridge/src/places/frontmatter.ts`](frontmatter.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](layer.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/agentRole.ts`](../agents/agentRole.ts.md)
- [`packages/harness-bridge/src/agents/layerKinds.ts`](../agents/layerKinds.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](../library/claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](piExtras.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/loadRole.ts`](../roles/loadRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isThinkingLevel`](#interface-isThinkingLevel) | function | ×2 | ×2 |  | `packages/harness-bridge/src/places/layerFile.ts:558-560` |
| [`readRoleChain`](#interface-readRoleChain) | function | ×2 | ×2 | A role file and the base roles it includes. Rejects `RoleError`, also for an include cycle. `readText` replaces reading… | `packages/harness-bridge/src/places/layerFile.ts:111-143` |
| [`RoleChain`](#interface-RoleChain) | type | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:75-85` |
| [`THINKING_LEVELS`](#interface-THINKING_LEVELS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:37-45` |
| [`parsePlaceFile`](#interface-parsePlaceFile) | function | ×1 | ×2 | Relative paths in `text` start at the folder of `source.path`. Rejects `PlaceError` `invalid`. | `packages/harness-bridge/src/places/layerFile.ts:88-104` |
| [`readAgentDirCopies`](#interface-readAgentDirCopies) | function | ×1 | ×1 | The `agentDirCopies` of a harness's extras; `extrasField` names the extras in an issue. | `packages/harness-bridge/src/places/layerFile.ts:466-485` |
| [`readRoleTextFromDisk`](#interface-readRoleTextFromDisk) | function | ×1 | ×2 |  | `packages/harness-bridge/src/places/layerFile.ts:145-147` |
| [`readTextFromDisk`](#interface-readTextFromDisk) | function | ×1 | ×2 | null when the file does not exist. | `packages/harness-bridge/src/places/layerFile.ts:150-156` |
| [`readTools`](#interface-readTools) | function | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:282-293` |

<a id="interface-isThinkingLevel"></a>

**`isThinkingLevel`** · `packages/harness-bridge/src/places/layerFile.ts:558-560` · function · ×2 files · ×2 uses

```ts
export function isThinkingLevel(value: unknown): value is ThinkingLevel
```

<a id="interface-readRoleChain"></a>

**`readRoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:111-143` · function · ×2 files · ×2 uses

```ts
export async function readRoleChain(
  path: string,
  readText: (absolutePath: string) => Promise<string | null> = readRoleTextFromDisk,
): Promise<RoleChain>
```

A role file and the base roles it includes. Rejects `RoleError`, also for an include cycle.
`readText` replaces reading role files from disk and answers null for a missing one; files they refer to are always
read from disk.

<a id="interface-RoleChain"></a>

**`RoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:75-85` · type · ×1 files · ×1 uses

```ts
export type RoleChain
```

<a id="interface-THINKING_LEVELS"></a>

**`THINKING_LEVELS`** · `packages/harness-bridge/src/places/layerFile.ts:37-45` · constant · ×1 files · ×1 uses

```ts
export const THINKING_LEVELS: Record<ThinkingLevel, true>
```

<a id="interface-parsePlaceFile"></a>

**`parsePlaceFile`** · `packages/harness-bridge/src/places/layerFile.ts:88-104` · function · ×1 files · ×2 uses

```ts
export async function parsePlaceFile(
  text: string,
  source: Extract<PlaceSource, { place: "global" | "project" }>,
): Promise<PlaceLayer>
```

Relative paths in `text` start at the folder of `source.path`. Rejects `PlaceError` `invalid`.

<a id="interface-readAgentDirCopies"></a>

**`readAgentDirCopies`** · `packages/harness-bridge/src/places/layerFile.ts:466-485` · function · ×1 files · ×1 uses

```ts
export function readAgentDirCopies(extras: Record<string, unknown>, extrasField: string, issues: string[]): string[]
```

The `agentDirCopies` of a harness's extras; `extrasField` names the extras in an issue.

<a id="interface-readRoleTextFromDisk"></a>

**`readRoleTextFromDisk`** · `packages/harness-bridge/src/places/layerFile.ts:145-147` · function · ×1 files · ×2 uses

```ts
export function readRoleTextFromDisk(path: string): Promise<string | null>
```

<a id="interface-readTextFromDisk"></a>

**`readTextFromDisk`** · `packages/harness-bridge/src/places/layerFile.ts:150-156` · function · ×1 files · ×2 uses

```ts
export async function readTextFromDisk(path: string, unreadable: (issue: string) => Error): Promise<string | null>
```

null when the file does not exist.

<a id="interface-readTools"></a>

**`readTools`** · `packages/harness-bridge/src/places/layerFile.ts:282-293` · function · ×1 files · ×1 uses

```ts
export function readTools(value: unknown, issues: string[]): BuiltinTool[]
```
