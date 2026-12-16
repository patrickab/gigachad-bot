# `src/frontend/features/pi/transcript.ts`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)

## Imported by

- [`src/frontend/features/factory/TaskSession.tsx`](../factory/TaskSession.tsx.md)
- [`src/frontend/features/factory/useTaskSession.ts`](../factory/useTaskSession.ts.md)
- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/FactoryNotices.tsx`](FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FoldedContext.tsx`](FoldedContext.tsx.md)
- [`src/frontend/features/pi/PiSessionPreview.tsx`](PiSessionPreview.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/coalescer.ts`](coalescer.ts.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/features/pi/outbox.ts`](outbox.ts.md)
- [`src/frontend/features/pi/protocol.ts`](protocol.ts.md)
- [`src/frontend/features/pi/usePiSession.ts`](usePiSession.ts.md)
- [`src/frontend/features/pi/useSessionFile.ts`](useSessionFile.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Transcript`](#interface-Transcript) | interface | ×9 | ×15 | What the transcript shows: confirmed messages (persisted entries), then live ones not yet confirmed, the streaming… | `src/frontend/features/pi/transcript.ts:15-33` |
| [`textOf`](#interface-textOf) | function | ×5 | ×7 | Plain text of a user or custom message's content. | `src/frontend/features/pi/transcript.ts:371-374` |
| [`Turn`](#interface-Turn) | interface | ×3 | ×6 | One prompt and everything up to the next: `messages[start, end)`, `start` the prompt (or a compaction). | `src/frontend/features/pi/transcript.ts:349-352` |
| [`transcriptOfEntries`](#interface-transcriptOfEntries) | function | ×3 | ×3 | A settled transcript of persisted `entries`, as an `attached` snapshot of an idle session would give. | `src/frontend/features/pi/transcript.ts:117-119` |
| [`splitSkill`](#interface-splitSkill) | function | ×2 | ×2 | Pi's expansion of `/skill:&lt;name> &lt;args>`: the skill's file in a `&lt;skill>` block, then the args. | `src/frontend/features/pi/transcript.ts:379-382` |
| [`EMPTY_TRANSCRIPT`](#interface-EMPTY_TRANSCRIPT) | constant | ×1 | ×2 |  | `src/frontend/features/pi/transcript.ts:35` |
| [`MessageMarks`](#interface-MessageMarks) | interface | ×1 | ×6 | What entry edits left on a confirmed message: a `context_edit` (omitted from or replaced in the model's context) and a… | `src/frontend/features/pi/transcript.ts:5-8` |
| [`ResyncEntries`](#interface-ResyncEntries) | interface | ×1 | ×1 | A host `resync` answer: `append` = entries after the cursor on the current branch, `replace` = the whole current branch. | `src/frontend/features/pi/transcript.ts:176-180` |
| [`SessionEntries`](#interface-SessionEntries) | type | ×1 | ×1 | `get_entries` data, live from a session or read from its file (`fetchPiSessionEntries`). | `src/frontend/features/pi/transcript.ts:42` |
| [`SkillBlock`](#interface-SkillBlock) | interface | ×1 | ×2 |  | `src/frontend/features/pi/transcript.ts:376` |
| [`TranscriptAction`](#interface-TranscriptAction) | type | ×1 | ×3 |  | `src/frontend/features/pi/transcript.ts:182-196` |
| [`committedRunsOf`](#interface-committedRunsOf) | function | ×1 | ×1 | Tool state by call id of the committed `toolResult` messages among `messages` (the shown ones). Changes per message,… | `src/frontend/features/pi/transcript.ts:328-336` |
| [`shownMessages`](#interface-shownMessages) | function | ×1 | ×1 | Confirmed messages, then the live ones, then the optimistic prompt: what the transcript renders. | `src/frontend/features/pi/transcript.ts:219-222` |
| [`transcriptReducer`](#interface-transcriptReducer) | function | ×1 | ×1 | The transcript after one action from the session hook. | `src/frontend/features/pi/transcript.ts:199-216` |
| [`turnsOf`](#interface-turnsOf) | function | ×1 | ×1 | Split the committed messages into turns. Messages before the first prompt (the system message) belong to none. | `src/frontend/features/pi/transcript.ts:359-368` |
| [`withLiveRuns`](#interface-withLiveRuns) | function | ×1 | ×1 | `committed` overridden by this connection's live runs (which carry durations); reads the live runs only besides one… | `src/frontend/features/pi/transcript.ts:339-346` |
| [`LIVE_OUTPUT_MAX_LINES`](#interface-LIVE_OUTPUT_MAX_LINES) | constant | ×0 | ×0 | Most lines of partial tool output kept while a tool runs. | `src/frontend/features/pi/transcript.ts:258` |
| [`SessionEntry`](#interface-SessionEntry) | type | ×0 | ×0 | A persisted session entry; only the types that become transcript messages are read. | `src/frontend/features/pi/transcript.ts:40` |
| [`reduceTranscript`](#interface-reduceTranscript) | function | ×0 | ×0 | The transcript after one Pi stdout record. Records it does not know leave it unchanged. | `src/frontend/features/pi/transcript.ts:274-313` |

<a id="interface-Transcript"></a>

**`Transcript`** · `src/frontend/features/pi/transcript.ts:15-33` · interface · ×9 files · ×15 uses

```ts
export interface Transcript
```

What the transcript shows: confirmed messages (persisted entries), then live ones not yet confirmed, the streaming reply and live tool state.

Live messages (`unconfirmed`, `optimistic`, `streaming`) are rendered after the confirmed ones and dropped once a snapshot or resync brings their entry (M2).

<a id="interface-textOf"></a>

**`textOf`** · `src/frontend/features/pi/transcript.ts:371-374` · function · ×5 files · ×7 uses

```ts
export function textOf(content: string | { type: string; text?: string }[]): string
```

Plain text of a user or custom message's content.

<a id="interface-Turn"></a>

**`Turn`** · `src/frontend/features/pi/transcript.ts:349-352` · interface · ×3 files · ×6 uses

```ts
export interface Turn
```

One prompt and everything up to the next: `messages[start, end)`, `start` the prompt (or a compaction).

<a id="interface-transcriptOfEntries"></a>

**`transcriptOfEntries`** · `src/frontend/features/pi/transcript.ts:117-119` · function · ×3 files · ×3 uses

```ts
export function transcriptOfEntries(entries: SessionEntries): Transcript
```

A settled transcript of persisted `entries`, as an `attached` snapshot of an idle session would give.

<a id="interface-splitSkill"></a>

**`splitSkill`** · `src/frontend/features/pi/transcript.ts:379-382` · function · ×2 files · ×2 uses

```ts
export function splitSkill(text: string): { skill?: SkillBlock; text: string }
```

Pi's expansion of `/skill:<name> <args>`: the skill's file in a `<skill>` block, then the args.

<a id="interface-EMPTY_TRANSCRIPT"></a>

**`EMPTY_TRANSCRIPT`** · `src/frontend/features/pi/transcript.ts:35` · constant · ×1 files · ×2 uses

```ts
export const EMPTY_TRANSCRIPT: Transcript
```

<a id="interface-MessageMarks"></a>

**`MessageMarks`** · `src/frontend/features/pi/transcript.ts:5-8` · interface · ×1 files · ×6 uses

```ts
export interface MessageMarks
```

What entry edits left on a confirmed message: a `context_edit` (omitted from or replaced in the model's context) and a `label`.

<a id="interface-ResyncEntries"></a>

**`ResyncEntries`** · `src/frontend/features/pi/transcript.ts:176-180` · interface · ×1 files · ×1 uses

```ts
export interface ResyncEntries
```

A host `resync` answer: `append` = entries after the cursor on the current branch, `replace` = the whole current branch.

<a id="interface-SessionEntries"></a>

**`SessionEntries`** · `src/frontend/features/pi/transcript.ts:42` · type · ×1 files · ×1 uses

```ts
export type SessionEntries
```

`get_entries` data, live from a session or read from its file (`fetchPiSessionEntries`).

<a id="interface-SkillBlock"></a>

**`SkillBlock`** · `src/frontend/features/pi/transcript.ts:376` · interface · ×1 files · ×2 uses

```ts
export interface SkillBlock
```

<a id="interface-TranscriptAction"></a>

**`TranscriptAction`** · `src/frontend/features/pi/transcript.ts:182-196` · type · ×1 files · ×3 uses

```ts
export type TranscriptAction
```

<a id="interface-committedRunsOf"></a>

**`committedRunsOf`** · `src/frontend/features/pi/transcript.ts:328-336` · function · ×1 files · ×1 uses

```ts
export function committedRunsOf(messages: AgentMessage[]): Record<string, ToolRun>
```

Tool state by call id of the committed `toolResult` messages among `messages` (the shown ones). Changes per message, not per tool-output frame.

<a id="interface-shownMessages"></a>

**`shownMessages`** · `src/frontend/features/pi/transcript.ts:219-222` · function · ×1 files · ×1 uses

```ts
export function shownMessages(transcript: Pick<Transcript, "messages" | "unconfirmed" | "optimistic">): AgentMessage[]
```

Confirmed messages, then the live ones, then the optimistic prompt: what the transcript renders.

<a id="interface-transcriptReducer"></a>

**`transcriptReducer`** · `src/frontend/features/pi/transcript.ts:199-216` · function · ×1 files · ×1 uses

```ts
export function transcriptReducer(transcript: Transcript, action: TranscriptAction): Transcript
```

The transcript after one action from the session hook.

<a id="interface-turnsOf"></a>

**`turnsOf`** · `src/frontend/features/pi/transcript.ts:359-368` · function · ×1 files · ×1 uses

```ts
export function turnsOf(messages: AgentMessage[]): Turn[]
```

Split the committed messages into turns. Messages before the first prompt (the system message) belong to none.

<a id="interface-withLiveRuns"></a>

**`withLiveRuns`** · `src/frontend/features/pi/transcript.ts:339-346` · function · ×1 files · ×1 uses

```ts
export function withLiveRuns(committed: Record<string, ToolRun>, live: Record<string, ToolRun>): Record<string, ToolRun>
```

`committed` overridden by this connection's live runs (which carry durations); reads the live runs only besides one copy of `committed`.

<a id="interface-LIVE_OUTPUT_MAX_LINES"></a>

**`LIVE_OUTPUT_MAX_LINES`** · `src/frontend/features/pi/transcript.ts:258` · constant · ×0 files · ×0 uses

```ts
export const LIVE_OUTPUT_MAX_LINES
```

Most lines of partial tool output kept while a tool runs.

<a id="interface-SessionEntry"></a>

**`SessionEntry`** · `src/frontend/features/pi/transcript.ts:40` · type · ×0 files · ×0 uses

```ts
export type SessionEntry
```

A persisted session entry; only the types that become transcript messages are read.

<a id="interface-reduceTranscript"></a>

**`reduceTranscript`** · `src/frontend/features/pi/transcript.ts:274-313` · function · ×0 files · ×0 uses

```ts
export function reduceTranscript(transcript: Transcript, event: PiEvent): Transcript
```

The transcript after one Pi stdout record. Records it does not know leave it unchanged.
