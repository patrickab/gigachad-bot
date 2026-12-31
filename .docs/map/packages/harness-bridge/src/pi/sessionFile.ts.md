# `packages/harness-bridge/src/pi/sessionFile.ts`

Parses a Pi session file into its header and entries and picks out the conversation branch that is active.

Pi stores a conversation as a tree in a JSONL file: rewinding starts a new branch and leaves the old one in place. This file declares the parts of Pi's format the engine reads and gives the path that counts, on which the transcript is built.

Consumes:
- The session file format as Pi 1.11 writes it, declared by hand

Provides:
- The header and entries of a file, or the entries of a part of one
- A second parse of a whole file that yields to the event loop between 2 MB slices and applies a given step to header and entries, for long files in the service
- The active branch, root first
- A stored custom message in the shape Pi streams it

Invariants:
- Pure: takes content, never a path
- The sliced parse answers the same header and entries as the one-step parse
- The leaf is the last entry line of the file

Facts:
- A line that is no JSON entry is skipped, as Pi does with one cut off mid-write; a first line that is no valid header rejects `invalid_input`
- The header's `readOnly` is the engine's own field, not Pi's: it marks a session whose processes see the workspace read-only
- The branch walk stops at a repeated id, so a file with cyclic parent links still ends
- A parent id that no entry has ends the walk without an error, so the branch then starts after the gap
- Entries are checked only for a type and an id; their other fields are trusted as declared
- A nested call's arguments are absent when Pi kept only their size, and its error text is cut to 500 characters
- A tool result's `usage` already holds what the tool's nested calls used
- `activeBranch` is the one walk from the leaf to the root, used by the transcript and the catalogue: it works on anything with `id` and `parentId`

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/files.ts`](../files.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/moveSession.ts`](service/moveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/recordedChange.ts`](service/recordedChange.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sendOnce.ts`](service/sendOnce.ts.md)
- [`packages/harness-bridge/src/pi/service/sessionFiles.ts`](service/sessionFiles.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)
- [`packages/harness-bridge/src/pi/transcriptItems.ts`](transcriptItems.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiEntry`](#interface-PiEntry) | type | ×10 | ×41 |  | `packages/harness-bridge/src/pi/sessionFile.ts:115` |
| [`activeBranch`](#interface-activeBranch) | function | ×7 | ×8 | The entries from the root to the leaf, which is the last of `entries`. | `packages/harness-bridge/src/pi/sessionFile.ts:161-172` |
| [`PiImageBlock`](#interface-PiImageBlock) | type | ×3 | ×11 | `data`: base64. | `packages/harness-bridge/src/pi/sessionFile.ts:24` |
| [`PiMessage`](#interface-PiMessage) | type | ×3 | ×14 |  | `packages/harness-bridge/src/pi/sessionFile.ts:89` |
| [`PiSessionHeader`](#interface-PiSessionHeader) | type | ×3 | ×6 |  | `packages/harness-bridge/src/pi/sessionFile.ts:11-20` |
| [`parseEntries`](#interface-parseEntries) | function | ×3 | ×4 | The entries of a part of a session file, in file order. | `packages/harness-bridge/src/pi/sessionFile.ts:156-158` |
| [`PiAssistantMessage`](#interface-PiAssistantMessage) | type | ×2 | ×11 |  | `packages/harness-bridge/src/pi/sessionFile.ts:40-50` |
| [`PiCustomEntry`](#interface-PiCustomEntry) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/sessionFile.ts:103` |
| [`PiCustomMessage`](#interface-PiCustomMessage) | type | ×1 | ×4 | An extension's message: a `custom_message` entry in the file, a `role: "custom"` message in the stream. | `packages/harness-bridge/src/pi/sessionFile.ts:80-87` |
| [`PiNestedCallRecord`](#interface-PiNestedCallRecord) | type | ×1 | ×1 | Pi's record of a call a tool made while it ran. | `packages/harness-bridge/src/pi/sessionFile.ts:52-62` |
| [`PiStopReason`](#interface-PiStopReason) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/sessionFile.ts:37` |
| [`PiTextBlock`](#interface-PiTextBlock) | type | ×1 | ×5 |  | `packages/harness-bridge/src/pi/sessionFile.ts:22` |
| [`PiToolCallBlock`](#interface-PiToolCallBlock) | type | ×1 | ×1 |  | `packages/harness-bridge/src/pi/sessionFile.ts:26` |
| [`PiToolResultMessage`](#interface-PiToolResultMessage) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/sessionFile.ts:63-78` |
| [`PiUsage`](#interface-PiUsage) | type | ×1 | ×2 |  | `packages/harness-bridge/src/pi/sessionFile.ts:28-35` |
| [`customMessageOf`](#interface-customMessageOf) | function | ×1 | ×1 | The message a `custom_message` entry stores, as Pi streams it; its `timestamp` is the entry's. | `packages/harness-bridge/src/pi/sessionFile.ts:175-178` |
| [`parseSessionFile`](#interface-parseSessionFile) | function | ×1 | ×1 | The header and the entries in file order, without broken lines; `invalid_input` for a file without a header. | `packages/harness-bridge/src/pi/sessionFile.ts:120-123` |
| [`parseSessionFileInSlices`](#interface-parseSessionFileInSlices) | function | ×1 | ×1 | `parseSessionFile` with turns of the event loop between slices of the content and one before it answers. `finish` is… | `packages/harness-bridge/src/pi/sessionFile.ts:129-153` |
| [`PiCustomMessageEntry`](#interface-PiCustomMessageEntry) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:96-102` |
| [`PiMessageEntry`](#interface-PiMessageEntry) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:92-95` |
| [`PiOtherEntry`](#interface-PiOtherEntry) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:104-114` |
| [`PiSessionFile`](#interface-PiSessionFile) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:117` |
| [`PiThinkingBlock`](#interface-PiThinkingBlock) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:25` |
| [`PiUnmappedMessage`](#interface-PiUnmappedMessage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:88` |
| [`PiUserMessage`](#interface-PiUserMessage) | type | ×0 | ×0 |  | `packages/harness-bridge/src/pi/sessionFile.ts:39` |

<a id="interface-PiEntry"></a>

**`PiEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:115` · type · ×10 files · ×41 uses

```ts
export type PiEntry
```

<a id="interface-activeBranch"></a>

**`activeBranch`** · `packages/harness-bridge/src/pi/sessionFile.ts:161-172` · function · ×7 files · ×8 uses

```ts
export function activeBranch<Entry extends { id: string; parentId: string | null }>(entries: readonly Entry[]): Entry[]
```

The entries from the root to the leaf, which is the last of `entries`.

<a id="interface-PiImageBlock"></a>

**`PiImageBlock`** · `packages/harness-bridge/src/pi/sessionFile.ts:24` · type · ×3 files · ×11 uses

```ts
export type PiImageBlock
```

`data`: base64.

<a id="interface-PiMessage"></a>

**`PiMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:89` · type · ×3 files · ×14 uses

```ts
export type PiMessage
```

<a id="interface-PiSessionHeader"></a>

**`PiSessionHeader`** · `packages/harness-bridge/src/pi/sessionFile.ts:11-20` · type · ×3 files · ×6 uses

```ts
export type PiSessionHeader
```

<a id="interface-parseEntries"></a>

**`parseEntries`** · `packages/harness-bridge/src/pi/sessionFile.ts:156-158` · function · ×3 files · ×4 uses

```ts
export function parseEntries(content: string | Uint8Array): PiEntry[]
```

The entries of a part of a session file, in file order.

<a id="interface-PiAssistantMessage"></a>

**`PiAssistantMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:40-50` · type · ×2 files · ×11 uses

```ts
export type PiAssistantMessage
```

<a id="interface-PiCustomEntry"></a>

**`PiCustomEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:103` · type · ×1 files · ×1 uses

```ts
export type PiCustomEntry
```

<a id="interface-PiCustomMessage"></a>

**`PiCustomMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:80-87` · type · ×1 files · ×4 uses

```ts
export type PiCustomMessage
```

An extension's message: a `custom_message` entry in the file, a `role: "custom"` message in the stream.

<a id="interface-PiNestedCallRecord"></a>

**`PiNestedCallRecord`** · `packages/harness-bridge/src/pi/sessionFile.ts:52-62` · type · ×1 files · ×1 uses

```ts
export type PiNestedCallRecord
```

Pi's record of a call a tool made while it ran.

<a id="interface-PiStopReason"></a>

**`PiStopReason`** · `packages/harness-bridge/src/pi/sessionFile.ts:37` · type · ×1 files · ×1 uses

```ts
export type PiStopReason
```

<a id="interface-PiTextBlock"></a>

**`PiTextBlock`** · `packages/harness-bridge/src/pi/sessionFile.ts:22` · type · ×1 files · ×5 uses

```ts
export type PiTextBlock
```

<a id="interface-PiToolCallBlock"></a>

**`PiToolCallBlock`** · `packages/harness-bridge/src/pi/sessionFile.ts:26` · type · ×1 files · ×1 uses

```ts
export type PiToolCallBlock
```

<a id="interface-PiToolResultMessage"></a>

**`PiToolResultMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:63-78` · type · ×1 files · ×2 uses

```ts
export type PiToolResultMessage
```

<a id="interface-PiUsage"></a>

**`PiUsage`** · `packages/harness-bridge/src/pi/sessionFile.ts:28-35` · type · ×1 files · ×2 uses

```ts
export type PiUsage
```

<a id="interface-customMessageOf"></a>

**`customMessageOf`** · `packages/harness-bridge/src/pi/sessionFile.ts:175-178` · function · ×1 files · ×1 uses

```ts
export function customMessageOf(entry: PiCustomMessageEntry): PiCustomMessage
```

The message a `custom_message` entry stores, as Pi streams it; its `timestamp` is the entry's.

<a id="interface-parseSessionFile"></a>

**`parseSessionFile`** · `packages/harness-bridge/src/pi/sessionFile.ts:120-123` · function · ×1 files · ×1 uses

```ts
export function parseSessionFile(content: string | Uint8Array): PiSessionFile
```

The header and the entries in file order, without broken lines; `invalid_input` for a file without a header.

<a id="interface-parseSessionFileInSlices"></a>

**`parseSessionFileInSlices`** · `packages/harness-bridge/src/pi/sessionFile.ts:129-153` · function · ×1 files · ×1 uses

```ts
export async function parseSessionFileInSlices(
  content: Buffer,
  finish: <Value>(value: Value) => Value,
): Promise<PiSessionFile>
```

`parseSessionFile` with turns of the event loop between slices of the content and one before it answers.
`finish` is applied to the header and each entry within their slice.

<a id="interface-PiCustomMessageEntry"></a>

**`PiCustomMessageEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:96-102` · type · ×0 files · ×0 uses

```ts
export type PiCustomMessageEntry
```

<a id="interface-PiMessageEntry"></a>

**`PiMessageEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:92-95` · type · ×0 files · ×0 uses

```ts
export type PiMessageEntry
```

<a id="interface-PiOtherEntry"></a>

**`PiOtherEntry`** · `packages/harness-bridge/src/pi/sessionFile.ts:104-114` · type · ×0 files · ×0 uses

```ts
export type PiOtherEntry
```

<a id="interface-PiSessionFile"></a>

**`PiSessionFile`** · `packages/harness-bridge/src/pi/sessionFile.ts:117` · type · ×0 files · ×0 uses

```ts
export type PiSessionFile
```

<a id="interface-PiThinkingBlock"></a>

**`PiThinkingBlock`** · `packages/harness-bridge/src/pi/sessionFile.ts:25` · type · ×0 files · ×0 uses

```ts
export type PiThinkingBlock
```

<a id="interface-PiUnmappedMessage"></a>

**`PiUnmappedMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:88` · type · ×0 files · ×0 uses

```ts
export type PiUnmappedMessage
```

<a id="interface-PiUserMessage"></a>

**`PiUserMessage`** · `packages/harness-bridge/src/pi/sessionFile.ts:39` · type · ×0 files · ×0 uses

```ts
export type PiUserMessage
```
