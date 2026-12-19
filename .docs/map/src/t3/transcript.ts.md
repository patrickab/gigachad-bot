# `src/t3/transcript.ts`

A session's transcript on the t3 fork and the images it references.

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/transcript.ts:26` |
| [`image`](#interface-image) | function | ×0 | ×0 |  | `src/t3/transcript.ts:51-53` |
| [`transcript`](#interface-transcript) | function | ×0 | ×0 |  | `src/t3/transcript.ts:35-49` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/transcript.ts:26` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-image"></a>

**`image`** · `src/t3/transcript.ts:51-53` · function · ×0 files · ×0 uses

```ts
export async function image(_wire: Wire, _id: ImageId): Promise<Uint8Array>
```

<a id="interface-transcript"></a>

**`transcript`** · `src/t3/transcript.ts:35-49` · function · ×0 files · ×0 uses

```ts
export async function transcript(
  wire: Wire,
  id: SessionId,
  opts: { cursor?: Cursor; limit?: number } = {},
): Promise<Page<TranscriptItem>>
```
