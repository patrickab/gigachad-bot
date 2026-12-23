# `packages/harness-bridge/src/pi/service/liveSession.ts`

A session whose Pi process the service runs: the process, the session's parsed conversation kept while it lives, and…

## Directory

- [`packages/harness-bridge/src/pi/service/`](../service.md)

## Imports

- [`packages/harness-bridge/src/pi/catalogue.ts`](../catalogue.ts.md)
- [`packages/harness-bridge/src/pi/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](../ids.ts.md)
- [`packages/harness-bridge/src/pi/launch.ts`](../launch.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](../piExtension.ts.md)
- [`packages/harness-bridge/src/pi/piProcess.ts`](../piProcess.ts.md)
- [`packages/harness-bridge/src/pi/service/server.ts`](server.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionFiles.ts`](sessionFiles.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](../sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](../transcriptItems.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/commands.ts`](commands.ts.md)
- [`packages/harness-bridge/src/pi/service/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/modelSwitch.ts`](modelSwitch.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/toolHooks.ts`](toolHooks.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveSession`](#interface-LiveSession) | class | ×10 | ×35 |  | `packages/harness-bridge/src/pi/service/liveSession.ts:139-537` |
| [`TurnPrompt`](#interface-TurnPrompt) | type | ×3 | ×12 | What a user message gives Pi: its text and its images. | `packages/harness-bridge/src/pi/service/liveSession.ts:94` |
| [`piPromptCommand`](#interface-piPromptCommand) | function | ×1 | ×1 | Pi's `prompt` command for `prompt`; a prompt without images carries no `images` field. | `packages/harness-bridge/src/pi/service/liveSession.ts:97-100` |
| [`PREVIEW_INTERVAL_MS`](#interface-PREVIEW_INTERVAL_MS) | constant | ×0 | ×0 | The shortest time between two previews of a streaming message that only change items already announced. | `packages/harness-bridge/src/pi/service/liveSession.ts:121` |
| [`PiEventObserver`](#interface-PiEventObserver) | type | ×0 | ×0 | What an operation group hears of Pi's events; taken in order, the next event waits for it. | `packages/harness-bridge/src/pi/service/liveSession.ts:137` |
| [`TurnListener`](#interface-TurnListener) | type | ×0 | ×0 | What the owner of a running turn hears of it. | `packages/harness-bridge/src/pi/service/liveSession.ts:103-108` |

<a id="interface-LiveSession"></a>

**`LiveSession`** · `packages/harness-bridge/src/pi/service/liveSession.ts:139-537` · class · ×10 files · ×35 uses

```ts
export class LiveSession
```

<a id="interface-TurnPrompt"></a>

**`TurnPrompt`** · `packages/harness-bridge/src/pi/service/liveSession.ts:94` · type · ×3 files · ×12 uses

```ts
export type TurnPrompt
```

What a user message gives Pi: its text and its images.

<a id="interface-piPromptCommand"></a>

**`piPromptCommand`** · `packages/harness-bridge/src/pi/service/liveSession.ts:97-100` · function · ×1 files · ×1 uses

```ts
export function piPromptCommand(prompt: TurnPrompt): PiRecord
```

Pi's `prompt` command for `prompt`; a prompt without images carries no `images` field.

<a id="interface-PREVIEW_INTERVAL_MS"></a>

**`PREVIEW_INTERVAL_MS`** · `packages/harness-bridge/src/pi/service/liveSession.ts:121` · constant · ×0 files · ×0 uses

```ts
export const PREVIEW_INTERVAL_MS
```

The shortest time between two previews of a streaming message that only change items already announced.

<a id="interface-PiEventObserver"></a>

**`PiEventObserver`** · `packages/harness-bridge/src/pi/service/liveSession.ts:137` · type · ×0 files · ×0 uses

```ts
export type PiEventObserver
```

What an operation group hears of Pi's events; taken in order, the next event waits for it.

<a id="interface-TurnListener"></a>

**`TurnListener`** · `packages/harness-bridge/src/pi/service/liveSession.ts:103-108` · type · ×0 files · ×0 uses

```ts
export type TurnListener
```

What the owner of a running turn hears of it.
