# `packages/harness-bridge/src/places/piExtras.ts`

Turns the Pi settings written in place and role files into what the Pi engine accepts.

Files may name extensions by relative path and ask for files to be copied from the user's Pi folder. The engine takes absolute paths and file contents, so this step fills them in before a thread is started.

Consumes:
- A merged place with its provenance
- The user's Pi agent folder, read anew at every call

Provides:
- A definition with absolute extension paths and copied file contents
- The copied files alone, for a caller that versions them

Facts:
- A relative extension resolves against the folder of the layer that listed it, found by matching the provenance item, so it depends on how the merge identifies list items
- A listed path that does not exist is skipped; other read failures reject `invalid_input`
- Entries of `agentDirCopies` are only checked by the place-file reader; extras from thread deviations reach this code unchecked

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/expandHome.ts`](expandHome.ts.md)
- [`packages/harness-bridge/src/places/piAgentDir.ts`](piAgentDir.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`completedDefinition`](#interface-completedDefinition) | function | ×2 | ×1 | `place`'s definition as the engine takes it: `extensions` absolute, `agentDirCopies` replaced by `agentDirFiles`. | `packages/harness-bridge/src/places/piExtras.ts:22-33` |
| [`copiedAgentDirFiles`](#interface-copiedAgentDirFiles) | function | ×1 | ×0 | The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent dir. | `packages/harness-bridge/src/places/piExtras.ts:36-51` |

<a id="interface-completedDefinition"></a>

**`completedDefinition`** · `packages/harness-bridge/src/places/piExtras.ts:22-33` · function · ×2 files · ×1 uses

```ts
export async function completedDefinition(
  place: Pick<ResolvedPlace, "definition" | "provenance">,
): Promise<AgentDefinition>
```

`place`'s definition as the engine takes it: `extensions` absolute, `agentDirCopies` replaced by `agentDirFiles`.

<a id="interface-copiedAgentDirFiles"></a>

**`copiedAgentDirFiles`** · `packages/harness-bridge/src/places/piExtras.ts:36-51` · function · ×1 files · ×0 uses

```ts
export async function copiedAgentDirFiles(extras: Json | undefined): Promise<Record<string, string>>
```

The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent dir.
