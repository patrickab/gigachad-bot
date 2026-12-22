# `packages/harness-bridge/src/t3/transcript.ts`

A session's transcript on the t3 fork and the images it references.

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/statusItems.ts`](statusItems.ts.md)
- [`packages/harness-bridge/src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`packages/harness-bridge/src/t3/turnControl.ts`](turnControl.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/contextBreakdown.ts`](contextBreakdown.ts.md)
- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)
- [`packages/harness-bridge/src/t3/events.ts`](events.ts.md)
- [`packages/harness-bridge/src/t3/runHooks.ts`](runHooks.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`storedTranscript`](#interface-storedTranscript) | function | ×3 | ×3 | The thread's stored fork items, oldest first. | `packages/harness-bridge/src/t3/transcript.ts:111-121` |
| [`MappedHistory`](#interface-MappedHistory) | type | ×1 | ×5 | A session's mapped items and its completed fold records, both oldest first: what a fold or prune record reads. | `packages/harness-bridge/src/t3/transcript.ts:97` |
| [`mapStoredHistory`](#interface-mapStoredHistory) | function | ×1 | ×1 |  | `packages/harness-bridge/src/t3/transcript.ts:99-108` |
| [`mapStoredItems`](#interface-mapStoredItems) | function | ×1 | ×1 | The contract's items of stored fork items, oldest first, each mapped with the items before it. | `packages/harness-bridge/src/t3/transcript.ts:92-94` |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 | Subagent items are proven only on claude-bare: Pi has no harness subagents, Codex's collab agents are untested. | `packages/harness-bridge/src/t3/transcript.ts:35` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/transcript.ts:37-40` |
| [`image`](#interface-image) | function | ×0 | ×0 | The bytes of a message image: a signed asset URL for attachment `id`, then its file; `not_found` when gone. | `packages/harness-bridge/src/t3/transcript.ts:71-81` |
| [`transcript`](#interface-transcript) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/transcript.ts:50-68` |

<a id="interface-storedTranscript"></a>

**`storedTranscript`** · `packages/harness-bridge/src/t3/transcript.ts:111-121` · function · ×3 files · ×3 uses

```ts
export async function storedTranscript(wire: Wire, id: SessionId): Promise<T3TurnItem[]>
```

The thread's stored fork items, oldest first.

<a id="interface-MappedHistory"></a>

**`MappedHistory`** · `packages/harness-bridge/src/t3/transcript.ts:97` · type · ×1 files · ×5 uses

```ts
export type MappedHistory
```

A session's mapped items and its completed fold records, both oldest first: what a fold or prune record reads.

<a id="interface-mapStoredHistory"></a>

**`mapStoredHistory`** · `packages/harness-bridge/src/t3/transcript.ts:99-108` · function · ×1 files · ×1 uses

```ts
export function mapStoredHistory(storedItems: readonly T3TurnItem[], harness: HarnessId): MappedHistory
```

<a id="interface-mapStoredItems"></a>

**`mapStoredItems`** · `packages/harness-bridge/src/t3/transcript.ts:92-94` · function · ×1 files · ×1 uses

```ts
export function mapStoredItems(storedItems: readonly T3TurnItem[], harness: HarnessId): TranscriptItem[]
```

The contract's items of stored fork items, oldest first, each mapped with the items before it.

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/transcript.ts:35` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

Subagent items are proven only on claude-bare: Pi has no harness subagents, Codex's collab agents are untested.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `packages/harness-bridge/src/t3/transcript.ts:37-40` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-image"></a>

**`image`** · `packages/harness-bridge/src/t3/transcript.ts:71-81` · function · ×0 files · ×0 uses

```ts
export async function image(wire: Wire, id: ImageId): Promise<Uint8Array>
```

The bytes of a message image: a signed asset URL for attachment `id`, then its file; `not_found` when gone.

<a id="interface-transcript"></a>

**`transcript`** · `packages/harness-bridge/src/t3/transcript.ts:50-68` · function · ×0 files · ×0 uses

```ts
export async function transcript(
  wire: Wire,
  id: SessionId,
  opts: { cursor?: Cursor; limit?: number } = {},
): Promise<Page<TranscriptItem>>
```
