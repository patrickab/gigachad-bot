# `packages/harness-bridge/src/pi/sessionFile.ts`

Parses a Pi session file into its header and entries and picks out the conversation branch that is active.

Pi stores a conversation as a tree in a JSONL file: rewinding starts a new branch and leaves the old one in place. This file declares the parts of Pi's format the engine reads and gives the path that counts, on which the transcript is built.

Consumes:
- The session file format as Pi 1.11 writes it, declared by hand

Provides:
- The header and entries of a file, or the entries of a part of one
- The active branch, root first
- A stored custom message in the shape Pi streams it

Invariants:
- Pure: takes content, never a path
- The leaf is the last entry line of the file

Facts:
- A line that is no JSON entry is skipped, as Pi does with one cut off mid-write; a first line that is no valid header rejects `invalid_input`
- The header's `readOnly` is the engine's own field, not Pi's: it marks a session whose processes see the workspace read-only
- The branch walk stops at a repeated id, so a file with cyclic parent links still ends
- A parent id that no entry has ends the walk without an error, so the branch then starts after the gap
- Entries are checked only for a type and an id; their other fields are trusted as declared
- A nested call's arguments are absent when Pi kept only their size, and its error text is cut to 500 characters
- A tool result's `usage` already holds what the tool's nested calls used

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](service/moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](service/recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionFiles.ts`](service/sessionFiles.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEntry`](#interface-PiEntry) | type | ×9 | ×37 |  | `packages/harness-bridge/src/pi/sessionFile.ts:120` |
| [`activeBranch`](#interface-activeBranch) | function | ×5 | ×6 | The entries from the root to the leaf (the last entry), following `parentId`; `[]` for no entries. | `packages/harness-bridge/src/pi/sessionFile.ts:138-148` |
| [`PiAssistantMessage`](#interface-PiAssistantMessage) | type | ×3 | ×13 |  | `packages/harness-bridge/src/pi/sessionFile.ts:42-52` |
| [`PiImageBlock`](#interface-PiImageBlock) | type | ×3 | ×11 | `data`: base64. | `packages/harness-bridge/src/pi/sessionFile.ts:25` |
| [`PiSessionHeader`](#interface-PiSessionHeader) | type | ×3 | ×6 |  | `packages/harness-bridge/src/pi/sessionFile.ts:12-21` |
| [`parseEntries`](#interface-parseEntries) | function | ×3 | ×4 | The entries on the lines of a part of a session file, in file order. | `packages/harness-bridge/src/pi/sessionFile.ts:133-135` |
| [`PiMessage`](#interface-PiMessage) | type | ×2 | ×13 |  | `packages/harness-bridge/src/pi/sessionFile.ts:94` |
| [`PiToolResultMessage`](#interface-PiToolResultMessage) | type | ×2 | ×4 | `nestedCalls`: the calls the tool made, of all depths in start order, set only when one ran. `usage`: what the tool… | `packages/harness-bridge/src/pi/sessionFile.ts:72-83` |
| [`PiUsage`](#interface-PiUsage) | type | ×2 | ×8 |  | `packages/harness-bridge/src/pi/sessionFile.ts:29-36` |
| [`parseSessionFile`](#interface-parseSessionFile) | function | ×2 | ×2 | The header and the entries of a session file, in file order. | `packages/harness-bridge/src/pi/sessionFile.ts:125-130` |
| [`PiCustomEntry`](#interface-PiCustomEntry) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/sessionFile.ts:108` |
| [`PiCustomMessage`](#interface-PiCustomMessage) | type | ×1 | ×4 | An extension's message: a `custom_message` entry in the file, a `role: "custom"` message in the stream. | `packages/harness-bridge/src/pi/sessionFile.ts:85-92` |
| [`PiNestedCallRecord`](#interface-PiNestedCallRecord) | type | ×1 | ×1 | Pi's record of a call a tool made while it ran (a codemode script's call): `id` is `&lt;callerId>/&lt;n>`; `arguments` is… | `packages/harness-bridge/src/pi/sessionFile.ts:57-65` |
| [`PiStopReason`](#interface-PiStopReason) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/sessionFile.ts:38` |
| [`PiTextBlock`](#interface-PiTextBlock) | type | ×1 | ×5 |  | `packages/harness-bridge/src/pi/sessionFile.ts:23` |
| [`PiToolCallBlock`](#interface-PiToolCallBlock) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/sessionFile.ts:27` |
| [`customMessageOf`](#interface-customMessageOf) | function | ×1 | ×1 | The message a `custom_message` entry stores, as Pi streams it; its `timestamp` is the entry's. | `packages/harness-bridge/src/pi/sessionFile.ts:151-154` |
| [`PiCustomMessageEntry`](#interface-PiCustomMessageEntry) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:101-107` |
| [`PiMessageEntry`](#interface-PiMessageEntry) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:97-100` |
| [`PiOtherEntry`](#interface-PiOtherEntry) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:109-119` |
| [`PiSessionFile`](#interface-PiSessionFile) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:122` |
| [`PiThinkingBlock`](#interface-PiThinkingBlock) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:26` |
| [`PiUnmappedMessage`](#interface-PiUnmappedMessage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:93` |
| [`PiUserMessage`](#interface-PiUserMessage) | type | ×0 | ×0 | Every message carries `timestamp` in ms. | `packages/harness-bridge/src/pi/sessionFile.ts:41` |

<a id="interface-PiEntry"></a>

**`PiEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:120` · type · ×9 files · ×37 uses

```ts
export type PiEntry
```

<a id="interface-activeBranch"></a>

**`activeBranch`** · `packages/harness-bridge/src/pi/sessionFile.ts:138-148` · function · ×5 files · ×6 uses

```ts
export function activeBranch(entries: readonly PiEntry[]): PiEntry[]
```

The entries from the root to the leaf (the last entry), following `parentId`; `[]` for no entries.

<a id="interface-PiAssistantMessage"></a>

**`PiAssistantMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:42-52` · type · ×3 files · ×13 uses

```ts
export type PiAssistantMessage
```

<a id="interface-PiImageBlock"></a>

**`PiImageBlock`** · `packages/harness-bridge/src/pi/sessionFile.ts:25` · type · ×3 files · ×11 uses

```ts
export type PiImageBlock
```

`data`: base64.

<a id="interface-PiSessionHeader"></a>

**`PiSessionHeader`** · `packages/harness-bridge/src/pi/sessionFile.ts:12-21` · type · ×3 files · ×6 uses

```ts
export type PiSessionHeader
```

<a id="interface-parseEntries"></a>

**`parseEntries`** · `packages/harness-bridge/src/pi/sessionFile.ts:133-135` · function · ×3 files · ×4 uses

```ts
export function parseEntries(content: string | Uint8Array): PiEntry[]
```

The entries on the lines of a part of a session file, in file order.

<a id="interface-PiMessage"></a>

**`PiMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:94` · type · ×2 files · ×13 uses

```ts
export type PiMessage
```

<a id="interface-PiToolResultMessage"></a>

**`PiToolResultMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:72-83` · type · ×2 files · ×4 uses

```ts
export type PiToolResultMessage
```

`nestedCalls`: the calls the tool made, of all depths in start order, set only when one ran. `usage`: what the tool
used (a script's nested calls and `models.*`), counted once as Pi counts it. `details`: the tool's own data beside its
output; the `edit` tool's `patch` is a unified patch, any tool's `card` is for people to see. `durationMs`:
how long the tool ran; absent when it did not run.

<a id="interface-PiUsage"></a>

**`PiUsage`** · `packages/harness-bridge/src/pi/sessionFile.ts:29-36` · type · ×2 files · ×8 uses

```ts
export type PiUsage
```

<a id="interface-parseSessionFile"></a>

**`parseSessionFile`** · `packages/harness-bridge/src/pi/sessionFile.ts:125-130` · function · ×2 files · ×2 uses

```ts
export function parseSessionFile(content: string | Uint8Array): PiSessionFile
```

The header and the entries of a session file, in file order.

<a id="interface-PiCustomEntry"></a>

**`PiCustomEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:108` · type · ×1 files · ×1 uses

```ts
export type PiCustomEntry
```

<a id="interface-PiCustomMessage"></a>

**`PiCustomMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:85-92` · type · ×1 files · ×4 uses

```ts
export type PiCustomMessage
```

An extension's message: a `custom_message` entry in the file, a `role: "custom"` message in the stream.

<a id="interface-PiNestedCallRecord"></a>

**`PiNestedCallRecord`** · `packages/harness-bridge/src/pi/sessionFile.ts:57-65` · type · ×1 files · ×1 uses

```ts
export type PiNestedCallRecord
```

Pi's record of a call a tool made while it ran (a codemode script's call): `id` is `<callerId>/<n>`; `arguments`
is absent when Pi kept only their size (`argumentsBytes`); `error` is cut to 500 characters.

<a id="interface-PiStopReason"></a>

**`PiStopReason`** · `packages/harness-bridge/src/pi/sessionFile.ts:38` · type · ×1 files · ×1 uses

```ts
export type PiStopReason
```

<a id="interface-PiTextBlock"></a>

**`PiTextBlock`** · `packages/harness-bridge/src/pi/sessionFile.ts:23` · type · ×1 files · ×5 uses

```ts
export type PiTextBlock
```

<a id="interface-PiToolCallBlock"></a>

**`PiToolCallBlock`** · `packages/harness-bridge/src/pi/sessionFile.ts:27` · type · ×1 files · ×1 uses

```ts
export type PiToolCallBlock
```

<a id="interface-customMessageOf"></a>

**`customMessageOf`** · `packages/harness-bridge/src/pi/sessionFile.ts:151-154` · function · ×1 files · ×1 uses

```ts
export function customMessageOf(entry: PiCustomMessageEntry): PiCustomMessage
```

The message a `custom_message` entry stores, as Pi streams it; its `timestamp` is the entry's.

<a id="interface-PiCustomMessageEntry"></a>

**`PiCustomMessageEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:101-107` · type · ×0 files · ×0 uses

```ts
export type PiCustomMessageEntry
```

<a id="interface-PiMessageEntry"></a>

**`PiMessageEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:97-100` · type · ×0 files · ×0 uses

```ts
export type PiMessageEntry
```

<a id="interface-PiOtherEntry"></a>

**`PiOtherEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:109-119` · type · ×0 files · ×0 uses

```ts
export type PiOtherEntry
```

<a id="interface-PiSessionFile"></a>

**`PiSessionFile`** · `packages/harness-bridge/src/pi/sessionFile.ts:122` · type · ×0 files · ×0 uses

```ts
export type PiSessionFile
```

<a id="interface-PiThinkingBlock"></a>

**`PiThinkingBlock`** · `packages/harness-bridge/src/pi/sessionFile.ts:26` · type · ×0 files · ×0 uses

```ts
export type PiThinkingBlock
```

<a id="interface-PiUnmappedMessage"></a>

**`PiUnmappedMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:93` · type · ×0 files · ×0 uses

```ts
export type PiUnmappedMessage
```

<a id="interface-PiUserMessage"></a>

**`PiUserMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:41` · type · ×0 files · ×0 uses

```ts
export type PiUserMessage
```

Every message carries `timestamp` in ms.
