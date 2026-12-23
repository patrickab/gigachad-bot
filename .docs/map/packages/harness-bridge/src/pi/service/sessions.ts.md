# `packages/harness-bridge/src/pi/service/sessions.ts`

The Pi service's sessions: what the session methods (`sessionMethods.ts`) answer, and the state every session operation…

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/definition.ts`](../definition.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/marks.ts`](../marks.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/models.ts`](models.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionFiles.ts`](sessionFiles.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)
- [`packages/harness-bridge/src/values.ts`](../../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/engine.ts`](../engine.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](fork.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionMethods.ts`](sessionMethods.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Sessions`](#interface-Sessions) | class | ×13 | ×27 |  | `packages/harness-bridge/src/pi/service/sessions.ts:114-512` |
| [`CreateSessionInput`](#interface-CreateSessionInput) | type | ×2 | ×2 |  | `packages/harness-bridge/src/pi/service/sessions.ts:88-97` |
| [`ListOptions`](#interface-ListOptions) | type | ×2 | ×2 |  | `packages/harness-bridge/src/pi/service/sessions.ts:99` |
| [`RunningTurn`](#interface-RunningTurn) | type | ×1 | ×3 | A turn running in this service, from its `send` until it ended. | `packages/harness-bridge/src/pi/service/sessions.ts:102` |
| [`SESSION_FORMAT_VERSION`](#interface-SESSION_FORMAT_VERSION) | constant | ×1 | ×1 | The header `version` of the session files Pi 1.11 writes. | `packages/harness-bridge/src/pi/service/sessions.ts:82` |
| [`requireWorkspace`](#interface-requireWorkspace) | function | ×1 | ×1 | Rejects `invalid_input` unless `workspace` is the absolute path of a directory. | `packages/harness-bridge/src/pi/service/sessions.ts:522-525` |
| [`sessionFileName`](#interface-sessionFileName) | function | ×1 | ×1 | Pi's name of a session file: `&lt;timestamp, : . as ->_&lt;id>.jsonl`. | `packages/harness-bridge/src/pi/service/sessions.ts:545-547` |

<a id="interface-Sessions"></a>

**`Sessions`** · `packages/harness-bridge/src/pi/service/sessions.ts:114-512` · class · ×13 files · ×27 uses

```ts
export class Sessions
```

<a id="interface-CreateSessionInput"></a>

**`CreateSessionInput`** · `packages/harness-bridge/src/pi/service/sessions.ts:88-97` · type · ×2 files · ×2 uses

```ts
export type CreateSessionInput
```

<a id="interface-ListOptions"></a>

**`ListOptions`** · `packages/harness-bridge/src/pi/service/sessions.ts:99` · type · ×2 files · ×2 uses

```ts
export type ListOptions
```

<a id="interface-RunningTurn"></a>

**`RunningTurn`** · `packages/harness-bridge/src/pi/service/sessions.ts:102` · type · ×1 files · ×3 uses

```ts
export type RunningTurn
```

A turn running in this service, from its `send` until it ended.

<a id="interface-SESSION_FORMAT_VERSION"></a>

**`SESSION_FORMAT_VERSION`** · `packages/harness-bridge/src/pi/service/sessions.ts:82` · constant · ×1 files · ×1 uses

```ts
export const SESSION_FORMAT_VERSION
```

The header `version` of the session files Pi 1.11 writes.

<a id="interface-requireWorkspace"></a>

**`requireWorkspace`** · `packages/harness-bridge/src/pi/service/sessions.ts:522-525` · function · ×1 files · ×1 uses

```ts
export async function requireWorkspace(workspace: string): Promise<void>
```

Rejects `invalid_input` unless `workspace` is the absolute path of a directory.

<a id="interface-sessionFileName"></a>

**`sessionFileName`** · `packages/harness-bridge/src/pi/service/sessions.ts:545-547` · function · ×1 files · ×1 uses

```ts
export function sessionFileName(createdAt: string, id: SessionId): string
```

Pi's name of a session file: `<timestamp, : . as ->_<id>.jsonl`.
