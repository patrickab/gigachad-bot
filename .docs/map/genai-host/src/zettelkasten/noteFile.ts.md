# `genai-host/src/zettelkasten/noteFile.ts`

Where the zettelkasten lies and how a note's file holds its header and its unread mark.

Consumes:
- ZK_ROOT, by default ~/zettelkasten

Provides:
- The zettelkasten folder, splitting of a note's header, and setting and removing the unread mark

Invariants:
- Pi's Node process loads it through extensions/zettelkasten.ts, so nothing in it or its imports may need Bun

## Directory

- [`genai-host/src/zettelkasten/`](../zettelkasten.md)

## Imported by

- [`genai-host/extensions/zettelkasten.ts`](../../extensions/zettelkasten.ts.md)
- [`genai-host/src/tools/zettelkasten.ts`](../tools/zettelkasten.ts.md)
- [`genai-host/src/zettelkasten/store.ts`](store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`zettelkastenDir`](#interface-zettelkastenDir) | constant | ×3 | ×12 | "ZK" is short for zettelkasten, German for a box of linked notes. | `genai-host/src/zettelkasten/noteFile.ts:12` |
| [`splitHeader`](#interface-splitHeader) | function | ×1 | ×2 | The YAML between the rules at the top of a note, and the text below them; undefined without such rules. | `genai-host/src/zettelkasten/noteFile.ts:15-18` |
| [`withUnreadMark`](#interface-withUnreadMark) | function | ×1 | ×1 | `source` marked as unread, the rest of it unchanged; a header that holds no entries is left alone. | `genai-host/src/zettelkasten/noteFile.ts:21-29` |
| [`withoutUnreadMark`](#interface-withoutUnreadMark) | function | ×1 | ×1 | `source` without the line that marks it as unread, the rest of it unchanged. | `genai-host/src/zettelkasten/noteFile.ts:32-35` |

<a id="interface-zettelkastenDir"></a>

**`zettelkastenDir`** · `genai-host/src/zettelkasten/noteFile.ts:12` · constant · ×3 files · ×12 uses

```ts
export const zettelkastenDir
```

"ZK" is short for zettelkasten, German for a box of linked notes.

<a id="interface-splitHeader"></a>

**`splitHeader`** · `genai-host/src/zettelkasten/noteFile.ts:15-18` · function · ×1 files · ×2 uses

```ts
export function splitHeader(source: string): { yaml: string; text: string } | undefined
```

The YAML between the rules at the top of a note, and the text below them; undefined without such rules.

<a id="interface-withUnreadMark"></a>

**`withUnreadMark`** · `genai-host/src/zettelkasten/noteFile.ts:21-29` · function · ×1 files · ×1 uses

```ts
export function withUnreadMark(source: string): string
```

`source` marked as unread, the rest of it unchanged; a header that holds no entries is left alone.

<a id="interface-withoutUnreadMark"></a>

**`withoutUnreadMark`** · `genai-host/src/zettelkasten/noteFile.ts:32-35` · function · ×1 files · ×1 uses

```ts
export function withoutUnreadMark(source: string): string
```

`source` without the line that marks it as unread, the rest of it unchanged.
