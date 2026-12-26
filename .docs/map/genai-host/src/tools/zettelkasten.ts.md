# `genai-host/src/tools/zettelkasten.ts`

The `zettelkasten_search`, `zettelkasten_read` and `zettelkasten_write` tools of gigachad's MCP tool server: agents…

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)
- [`genai-host/src/zettelkasten/sortNote.ts`](../zettelkasten/sortNote.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](../zettelkasten/store.ts.md)
- [`genai-host/src/zettelkasten/writeRequest.ts`](../zettelkasten/writeRequest.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportLostNotes`](#interface-reportLostNotes) | function | ×1 | ×1 | `ZettelkastenTools.reportLostNotes` of the production tools; call it once the tool server runs. | `genai-host/src/tools/zettelkasten.ts:85-87` |
| [`zettelkastenTools`](#interface-zettelkastenTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/zettelkasten.ts:79-82` |
| [`ZettelkastenTools`](#interface-ZettelkastenTools) | type | ×0 | ×0 |  | `genai-host/src/tools/zettelkasten.ts:71-75` |
| [`createZettelkastenTools`](#interface-createZettelkastenTools) | function | ×0 | ×0 | The tools, with the notes being written kept in the file `writesPath`. | `genai-host/src/tools/zettelkasten.ts:90-191` |

<a id="interface-reportLostNotes"></a>

**`reportLostNotes`** · `genai-host/src/tools/zettelkasten.ts:85-87` · function · ×1 files · ×1 uses

```ts
export async function reportLostNotes(): Promise<void>
```

`ZettelkastenTools.reportLostNotes` of the production tools; call it once the tool server runs.

<a id="interface-zettelkastenTools"></a>

**`zettelkastenTools`** · `genai-host/src/tools/zettelkasten.ts:79-82` · constant · ×1 files · ×1 uses

```ts
export const zettelkastenTools: ToolFactory
```

<a id="interface-ZettelkastenTools"></a>

**`ZettelkastenTools`** · `genai-host/src/tools/zettelkasten.ts:71-75` · type · ×0 files · ×0 uses

```ts
export type ZettelkastenTools
```

<a id="interface-createZettelkastenTools"></a>

**`createZettelkastenTools`** · `genai-host/src/tools/zettelkasten.ts:90-191` · function · ×0 files · ×0 uses

```ts
export function createZettelkastenTools(deps: ToolDeps, writesPath: string): ZettelkastenTools
```

The tools, with the notes being written kept in the file `writesPath`.
