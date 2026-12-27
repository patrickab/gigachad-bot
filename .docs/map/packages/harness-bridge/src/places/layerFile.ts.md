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
- The list of thinking levels and the split of a markdown file into frontmatter and body, also used for agent files by `agents/`
- The check of a role's tool list, also applied by `agents/agentRole.ts` to an agent run alone

Invariants:
- Role file problems throw `RoleError`, place file problems `PlaceError`
- Relative paths resolve against the file's own folder, a leading `~` against the home directory
- A role file without `include` must set the default harness and model; with `include` its defaults are optional
- A role's `name` must equal its file stem, and the file must end in `.role.md`
- An include cycle is refused

Facts:
- The `---` lines of an agent file may end in spaces or tabs, those of role and place files may not
- The replaceable text reader covers only the role files themselves: `role:` context files and a handoff schema file are always read from disk
- `defaults.thinking` written empty is refused, unlike an empty harness or model in a file with optional defaults
- A `harness.<id>` block that is not a mapping is kept as opaque extras without checks
- Unknown fields are errors, except inside a `harness.<id>` block, where they are kept as extras, so a new frontmatter field must be added to the field lists here
- `categories_findings_additional` is a role-file-only key that bypasses the layers and the merge step: its maps are added up over the chain here, and a name in two files of the chain is a `RoleError`
- Workspace context files are not checked for existence here

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/expandHome.ts`](expandHome.ts.md)
- [`packages/harness-bridge/src/places/layer.ts`](layer.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/agentRole.ts`](../agents/agentRole.ts.md)
- [`packages/harness-bridge/src/agents/layerKinds.ts`](../agents/layerKinds.ts.md)
- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](../agents/ownAgentSource.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](../library/claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)
- [`packages/harness-bridge/src/roles/loadRole.ts`](../roles/loadRole.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isThinkingLevel`](#interface-isThinkingLevel) | function | ×2 | ×2 |  | `packages/harness-bridge/src/places/layerFile.ts:685-687` |
| [`readRoleChain`](#interface-readRoleChain) | function | ×2 | ×2 | Read a role file and its `include` chain. `readText` replaces reading from disk (e.g. from a commit); it answers `null`… | `packages/harness-bridge/src/places/layerFile.ts:139-173` |
| [`splitFrontmatter`](#interface-splitFrontmatter) | function | ×2 | ×3 | Split the file into its parsed frontmatter and the body without leading and trailing blank lines. | `packages/harness-bridge/src/places/layerFile.ts:295-324` |
| [`THINKING_LEVELS`](#interface-THINKING_LEVELS) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:61-69` |
| [`parsePlaceFile`](#interface-parsePlaceFile) | function | ×1 | ×2 | Parse a place file's text; relative paths resolve against the folder of `source.path`. Throws `PlaceError` `invalid`… | `packages/harness-bridge/src/places/layerFile.ts:117-132` |
| [`readTools`](#interface-readTools) | function | ×1 | ×1 |  | `packages/harness-bridge/src/places/layerFile.ts:374-385` |
| [`roleFromChain`](#interface-roleFromChain) | function | ×1 | ×1 | Today's `Role` of `chain` with the fields of `layer`: a single role layer, or the chain merged into one. Name, path and… | `packages/harness-bridge/src/places/layerFile.ts:179-203` |
| [`RoleChain`](#interface-RoleChain) | type | ×0 | ×0 |  | `packages/harness-bridge/src/places/layerFile.ts:102-114` |

<a id="interface-isThinkingLevel"></a>

**`isThinkingLevel`** · `packages/harness-bridge/src/places/layerFile.ts:685-687` · function · ×2 files · ×2 uses

```ts
export function isThinkingLevel(value: unknown): value is ThinkingLevel
```

<a id="interface-readRoleChain"></a>

**`readRoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:139-173` · function · ×2 files · ×2 uses

```ts
export async function readRoleChain(
  path: string,
  readText: (absolutePath: string) => Promise<string | null> = readTextFromDisk,
): Promise<RoleChain>
```

Read a role file and its `include` chain. `readText` replaces reading from disk (e.g. from a commit); it answers
`null` for a missing file. Throws `RoleError`: `not_found` (path: the missing file), `invalid` (a file's problems,
an include cycle, a chain that sets no `defaults.harness` or `defaults.model`).

<a id="interface-splitFrontmatter"></a>

**`splitFrontmatter`** · `packages/harness-bridge/src/places/layerFile.ts:295-324` · function · ×2 files · ×3 uses

```ts
export function splitFrontmatter(
  text: string,
  kind: FileKind,
  invalid: InvalidFileError,
): { frontmatter: Record<string, unknown>; body: string }
```

Split the file into its parsed frontmatter and the body without leading and trailing blank lines.

<a id="interface-THINKING_LEVELS"></a>

**`THINKING_LEVELS`** · `packages/harness-bridge/src/places/layerFile.ts:61-69` · constant · ×1 files · ×1 uses

```ts
export const THINKING_LEVELS: Record<ThinkingLevel, true>
```

<a id="interface-parsePlaceFile"></a>

**`parsePlaceFile`** · `packages/harness-bridge/src/places/layerFile.ts:117-132` · function · ×1 files · ×2 uses

```ts
export async function parsePlaceFile(
  text: string,
  source: Extract<PlaceSource, { place: "global" | "project" }>,
): Promise<PlaceLayer>
```

Parse a place file's text; relative paths resolve against the folder of `source.path`. Throws `PlaceError` `invalid` (path: `source.path`).

<a id="interface-readTools"></a>

**`readTools`** · `packages/harness-bridge/src/places/layerFile.ts:374-385` · function · ×1 files · ×1 uses

```ts
export function readTools(value: unknown, issues: string[]): BuiltinTool[]
```

<a id="interface-roleFromChain"></a>

**`roleFromChain`** · `packages/harness-bridge/src/places/layerFile.ts:179-203` · function · ×1 files · ×1 uses

```ts
export function roleFromChain<H = unknown>(chain: RoleChain, layer: PlaceLayer): Role<H>
```

Today's `Role` of `chain` with the fields of `layer`: a single role layer, or the chain merged into one.
Name, path and handoff are the chain's; defaults are the nearest of the chain; `worktree` is the layer's.

<a id="interface-RoleChain"></a>

**`RoleChain`** · `packages/harness-bridge/src/places/layerFile.ts:102-114` · type · ×0 files · ×0 uses

```ts
export type RoleChain
```
