# `src/pi/sessionFile.ts`

Pure reader of a Pi session file's text: header, entries and the active branch, with hand-declared Pi entry types.

Takes the file's content (string or bytes), never a path. Skips lines that are no JSON (as Pi does) and rejects invalid_input when the first line is no valid header, where Pi would exit. Does no version migration: an entry without a string id is dropped.

Consumes:
- Pi 1.11 session file text (JSONL) read by the caller

Provides:
- parseSessionFile(content) -> {header, entries}
- activeBranch(entries): root-to-leaf walk by parentId from the last entry line; stops at an id already seen, so a malformed parentId cycle ends the walk
- customMessageOf(entry): a custom_message entry as the role:custom message Pi streams, timestamp = entry's
- hand-declared Pi header, entry, message and content-block types, including a tool result's `nestedCalls` record (PiNestedCallRecord) and `usage`

Invariants:
- leaf = last entry line of the file (Pi's own rule on load)
- the header must be the first line and carry string id and cwd
- a line that is no object with string type and id, or has type 'session', is not an entry
- declared fields are not validated at read time: a malformed `nestedCalls` or `usage` passes as typed

Facts:
- imports nothing from Pi's package
- used by the stored path (service/sessions.ts, checkpoints.ts, fork.ts, modelSwitch.ts) and the live path (liveSession.ts, runUsage.ts)
- a tool result's `details` is still not declared and never read

## Directory

- [`src/pi/`](../pi.md)

## Imported by

- [`src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`src/pi/service/fork.ts`](service/fork.ts.md)
- [`src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`src/pi/service/modelSwitch.ts`](service/modelSwitch.ts.md)
- [`src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`parseSessionFile`](#interface-parseSessionFile) | function | ×5 | ×7 | The header and the entries of a session file, in file order. | `src/pi/sessionFile.ts:117-128` |
| [`PiEntry`](#interface-PiEntry) | type | ×4 | ×31 |  | `src/pi/sessionFile.ts:112` |
| [`activeBranch`](#interface-activeBranch) | function | ×4 | ×5 | The entries from the root to the leaf (the last entry), following `parentId`; `[]` for no entries. | `src/pi/sessionFile.ts:131-141` |
| [`PiAssistantMessage`](#interface-PiAssistantMessage) | type | ×3 | ×8 |  | `src/pi/sessionFile.ts:39-48` |
| [`PiImageBlock`](#interface-PiImageBlock) | type | ×2 | ×8 | `data`: base64. | `src/pi/sessionFile.ts:22` |
| [`PiMessage`](#interface-PiMessage) | type | ×2 | ×11 |  | `src/pi/sessionFile.ts:86` |
| [`PiUsage`](#interface-PiUsage) | type | ×2 | ×8 |  | `src/pi/sessionFile.ts:26-33` |
| [`PiCustomEntry`](#interface-PiCustomEntry) | type | ×1 | ×1 |  | `src/pi/sessionFile.ts:100` |
| [`PiCustomMessage`](#interface-PiCustomMessage) | type | ×1 | ×2 | An extension's message: a `custom_message` entry in the file, a `role: "custom"` message in the stream. | `src/pi/sessionFile.ts:77-84` |
| [`PiNestedCallRecord`](#interface-PiNestedCallRecord) | type | ×1 | ×1 | Pi's record of a call a tool made while it ran (a codemode script's call): `id` is `&lt;callerId>/&lt;n>`; `arguments` is… | `src/pi/sessionFile.ts:53-61` |
| [`PiSessionHeader`](#interface-PiSessionHeader) | type | ×1 | ×2 |  | `src/pi/sessionFile.ts:11-18` |
| [`PiTextBlock`](#interface-PiTextBlock) | type | ×1 | ×5 |  | `src/pi/sessionFile.ts:20` |
| [`PiToolCallBlock`](#interface-PiToolCallBlock) | type | ×1 | ×1 |  | `src/pi/sessionFile.ts:24` |
| [`PiToolResultMessage`](#interface-PiToolResultMessage) | type | ×1 | ×2 | `nestedCalls`: the calls the tool made, of all depths in start order, set only when one ran. `usage`: what the tool… | `src/pi/sessionFile.ts:66-75` |
| [`customMessageOf`](#interface-customMessageOf) | function | ×1 | ×1 | The message a `custom_message` entry stores, as Pi streams it; its `timestamp` is the entry's. | `src/pi/sessionFile.ts:144-147` |
| [`PiCustomMessageEntry`](#interface-PiCustomMessageEntry) | type | ×0 | ×0 |  | `src/pi/sessionFile.ts:93-99` |
| [`PiMessageEntry`](#interface-PiMessageEntry) | type | ×0 | ×0 |  | `src/pi/sessionFile.ts:89-92` |
| [`PiOtherEntry`](#interface-PiOtherEntry) | type | ×0 | ×0 |  | `src/pi/sessionFile.ts:101-111` |
| [`PiSessionFile`](#interface-PiSessionFile) | type | ×0 | ×0 |  | `src/pi/sessionFile.ts:114` |
| [`PiStopReason`](#interface-PiStopReason) | type | ×0 | ×0 |  | `src/pi/sessionFile.ts:35` |
| [`PiThinkingBlock`](#interface-PiThinkingBlock) | type | ×0 | ×0 |  | `src/pi/sessionFile.ts:23` |
| [`PiUnmappedMessage`](#interface-PiUnmappedMessage) | type | ×0 | ×0 |  | `src/pi/sessionFile.ts:85` |
| [`PiUserMessage`](#interface-PiUserMessage) | type | ×0 | ×0 | Every message carries `timestamp` in ms. | `src/pi/sessionFile.ts:38` |

<a id="interface-parseSessionFile"></a>

**`parseSessionFile`** · `src/pi/sessionFile.ts:117-128` · function · ×5 files · ×7 uses

```ts
export function parseSessionFile(content: string | Uint8Array): PiSessionFile
```

The header and the entries of a session file, in file order.

<a id="interface-PiEntry"></a>

**`PiEntry`** · `src/pi/sessionFile.ts:112` · type · ×4 files · ×31 uses

```ts
export type PiEntry
```

<a id="interface-activeBranch"></a>

**`activeBranch`** · `src/pi/sessionFile.ts:131-141` · function · ×4 files · ×5 uses

```ts
export function activeBranch(entries: readonly PiEntry[]): PiEntry[]
```

The entries from the root to the leaf (the last entry), following `parentId`; `[]` for no entries.

<a id="interface-PiAssistantMessage"></a>

**`PiAssistantMessage`** · `src/pi/sessionFile.ts:39-48` · type · ×3 files · ×8 uses

```ts
export type PiAssistantMessage
```

<a id="interface-PiImageBlock"></a>

**`PiImageBlock`** · `src/pi/sessionFile.ts:22` · type · ×2 files · ×8 uses

```ts
export type PiImageBlock
```

`data`: base64.

<a id="interface-PiMessage"></a>

**`PiMessage`** · `src/pi/sessionFile.ts:86` · type · ×2 files · ×11 uses

```ts
export type PiMessage
```

<a id="interface-PiUsage"></a>

**`PiUsage`** · `src/pi/sessionFile.ts:26-33` · type · ×2 files · ×8 uses

```ts
export type PiUsage
```

<a id="interface-PiCustomEntry"></a>

**`PiCustomEntry`** · `src/pi/sessionFile.ts:100` · type · ×1 files · ×1 uses

```ts
export type PiCustomEntry
```

<a id="interface-PiCustomMessage"></a>

**`PiCustomMessage`** · `src/pi/sessionFile.ts:77-84` · type · ×1 files · ×2 uses

```ts
export type PiCustomMessage
```

An extension's message: a `custom_message` entry in the file, a `role: "custom"` message in the stream.

<a id="interface-PiNestedCallRecord"></a>

**`PiNestedCallRecord`** · `src/pi/sessionFile.ts:53-61` · type · ×1 files · ×1 uses

```ts
export type PiNestedCallRecord
```

Pi's record of a call a tool made while it ran (a codemode script's call): `id` is `<callerId>/<n>`; `arguments`
is absent when Pi kept only their size (`argumentsBytes`); `error` is cut to 500 characters.

<a id="interface-PiSessionHeader"></a>

**`PiSessionHeader`** · `src/pi/sessionFile.ts:11-18` · type · ×1 files · ×2 uses

```ts
export type PiSessionHeader
```

<a id="interface-PiTextBlock"></a>

**`PiTextBlock`** · `src/pi/sessionFile.ts:20` · type · ×1 files · ×5 uses

```ts
export type PiTextBlock
```

<a id="interface-PiToolCallBlock"></a>

**`PiToolCallBlock`** · `src/pi/sessionFile.ts:24` · type · ×1 files · ×1 uses

```ts
export type PiToolCallBlock
```

<a id="interface-PiToolResultMessage"></a>

**`PiToolResultMessage`** · `src/pi/sessionFile.ts:66-75` · type · ×1 files · ×2 uses

```ts
export type PiToolResultMessage
```

`nestedCalls`: the calls the tool made, of all depths in start order, set only when one ran. `usage`: what the tool
used (a script's nested calls and `models.*`), counted once as Pi counts it.

<a id="interface-customMessageOf"></a>

**`customMessageOf`** · `src/pi/sessionFile.ts:144-147` · function · ×1 files · ×1 uses

```ts
export function customMessageOf(entry: PiCustomMessageEntry): PiCustomMessage
```

The message a `custom_message` entry stores, as Pi streams it; its `timestamp` is the entry's.

<a id="interface-PiCustomMessageEntry"></a>

**`PiCustomMessageEntry`** · `src/pi/sessionFile.ts:93-99` · type · ×0 files · ×0 uses

```ts
export type PiCustomMessageEntry
```

<a id="interface-PiMessageEntry"></a>

**`PiMessageEntry`** · `src/pi/sessionFile.ts:89-92` · type · ×0 files · ×0 uses

```ts
export type PiMessageEntry
```

<a id="interface-PiOtherEntry"></a>

**`PiOtherEntry`** · `src/pi/sessionFile.ts:101-111` · type · ×0 files · ×0 uses

```ts
export type PiOtherEntry
```

<a id="interface-PiSessionFile"></a>

**`PiSessionFile`** · `src/pi/sessionFile.ts:114` · type · ×0 files · ×0 uses

```ts
export type PiSessionFile
```

<a id="interface-PiStopReason"></a>

**`PiStopReason`** · `src/pi/sessionFile.ts:35` · type · ×0 files · ×0 uses

```ts
export type PiStopReason
```

<a id="interface-PiThinkingBlock"></a>

**`PiThinkingBlock`** · `src/pi/sessionFile.ts:23` · type · ×0 files · ×0 uses

```ts
export type PiThinkingBlock
```

<a id="interface-PiUnmappedMessage"></a>

**`PiUnmappedMessage`** · `src/pi/sessionFile.ts:85` · type · ×0 files · ×0 uses

```ts
export type PiUnmappedMessage
```

<a id="interface-PiUserMessage"></a>

**`PiUserMessage`** · `src/pi/sessionFile.ts:38` · type · ×0 files · ×0 uses

```ts
export type PiUserMessage
```

Every message carries `timestamp` in ms.
