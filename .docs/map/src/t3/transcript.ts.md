# `src/t3/transcript.ts`

A session's transcript on the t3 fork and the images it references.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/turnControl.ts`](turnControl.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 | Subagent items are proven only on claude-bare: Pi has no harness subagents, Codex's collab agents are untested. | `src/t3/transcript.ts:29` |
| [`UNPROVEN_CAPABILITIES_BY_HARNESS`](#interface-UNPROVEN_CAPABILITIES_BY_HARNESS) | constant | ×0 | ×0 |  | `src/t3/transcript.ts:31-34` |
| [`image`](#interface-image) | function | ×0 | ×0 |  | `src/t3/transcript.ts:59-61` |
| [`transcript`](#interface-transcript) | function | ×0 | ×0 |  | `src/t3/transcript.ts:43-57` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/transcript.ts:29` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

Subagent items are proven only on claude-bare: Pi has no harness subagents, Codex's collab agents are untested.

<a id="interface-UNPROVEN_CAPABILITIES_BY_HARNESS"></a>

**`UNPROVEN_CAPABILITIES_BY_HARNESS`** · `src/t3/transcript.ts:31-34` · constant · ×0 files · ×0 uses

```ts
export const UNPROVEN_CAPABILITIES_BY_HARNESS: UnprovenCapabilitiesByHarness
```

<a id="interface-image"></a>

**`image`** · `src/t3/transcript.ts:59-61` · function · ×0 files · ×0 uses

```ts
export async function image(_wire: Wire, _id: ImageId): Promise<Uint8Array>
```

<a id="interface-transcript"></a>

**`transcript`** · `src/t3/transcript.ts:43-57` · function · ×0 files · ×0 uses

```ts
export async function transcript(
  wire: Wire,
  id: SessionId,
  opts: { cursor?: Cursor; limit?: number } = {},
): Promise<Page<TranscriptItem>>
```
