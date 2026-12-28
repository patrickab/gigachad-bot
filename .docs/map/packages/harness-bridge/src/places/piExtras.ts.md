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
- A listed path that does not exist is skipped; other read failures reject `invalid_input`
- A relative extension resolves against the folder of the layer that listed it, taken by position: the provenance entries of `extras.extensions` that are not hidden must stand in the order of the definition's list, which `ProvenanceEntry` promises
- `agentDirCopies` are checked here again, because thread deviations reach this code without the file reader's checks

## Directory

- [`packages/harness-bridge/src/places/`](../places.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/expandHome.ts`](expandHome.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](layerFile.ts.md)
- [`packages/harness-bridge/src/places/piAgentDir.ts`](piAgentDir.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](resolvePlace.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`completedDefinition`](#interface-completedDefinition) | function | ×2 | ×1 | `place`'s definition with its `extensions` absolute and its `agentDirCopies` read into `agentDirFiles`. | `packages/harness-bridge/src/places/piExtras.ts:16-28` |
| [`checkedAgentDirCopies`](#interface-checkedAgentDirCopies) | function | ×1 | ×1 | The `agentDirCopies` of `extras`; throws `invalid_input` when one leaves the agent dir or is no path a copy may have. | `packages/harness-bridge/src/places/piExtras.ts:52-58` |
| [`copiedAgentDirFiles`](#interface-copiedAgentDirFiles) | function | ×1 | ×0 | The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent dir.… | `packages/harness-bridge/src/places/piExtras.ts:34-49` |

<a id="interface-completedDefinition"></a>

**`completedDefinition`** · `packages/harness-bridge/src/places/piExtras.ts:16-28` · function · ×2 files · ×1 uses

```ts
export async function completedDefinition(
  place: Pick<ResolvedPlace, "definition" | "provenance">,
): Promise<AgentDefinition>
```

`place`'s definition with its `extensions` absolute and its `agentDirCopies` read into `agentDirFiles`.

<a id="interface-checkedAgentDirCopies"></a>

**`checkedAgentDirCopies`** · `packages/harness-bridge/src/places/piExtras.ts:52-58` · function · ×1 files · ×1 uses

```ts
export function checkedAgentDirCopies(extras: Json | undefined): string[]
```

The `agentDirCopies` of `extras`; throws `invalid_input` when one leaves the agent dir or is no path a copy may have.

<a id="interface-copiedAgentDirFiles"></a>

**`copiedAgentDirFiles`** · `packages/harness-bridge/src/places/piExtras.ts:34-49` · function · ×1 files · ×0 uses

```ts
export async function copiedAgentDirFiles(extras: Json | undefined): Promise<Record<string, string>>
```

The content of every file the `agentDirCopies` of `extras` list, keyed by its path relative to the user's Pi agent
dir. A listed path that does not exist is skipped; one that is invalid or unreadable rejects `invalid_input`.
