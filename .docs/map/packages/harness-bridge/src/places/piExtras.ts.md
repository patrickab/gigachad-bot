# `packages/harness-bridge/src/places/piExtras.ts`

Completes a place's Pi extras: turns what place and role files write into what the Pi engine takes. The one home of…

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
