# `packages/harness-bridge/src/library/claudeFormats.ts`

Lists the outside agent formats the library can read: Claude's plugin bundle and Claude's agent file.

Consumes:
- The readers of a Claude plugin bundle and of a Claude agent file

Provides:
- The formats in the order bundle first, then agent file

Invariants:
- What the readers answer names absolute paths below the given path, so the installed content has to stay there

## Directory

- [`packages/harness-bridge/src/library/`](../library.md)

## Imports

- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/library/claudeBundle.ts`](claudeBundle.ts.md)
- [`packages/harness-bridge/src/library/types.ts`](types.ts.md)

## Imported by

- [`packages/harness-bridge/src/library/library.ts`](library.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`claudeFormats`](#interface-claudeFormats) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/library/claudeFormats.ts:7-10` |

<a id="interface-claudeFormats"></a>

**`claudeFormats`** · `packages/harness-bridge/src/library/claudeFormats.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const claudeFormats: readonly AgentFormat[]
```
