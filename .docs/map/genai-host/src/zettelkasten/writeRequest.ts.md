# `genai-host/src/zettelkasten/writeRequest.ts`

Words the request for a new zettelkasten note to a thread's model and splits its Markdown answer into the note.

Consumes:
- The topic, the user's focus and the names of existing notes to link to

Provides:
- The request text
- The title, one-line summary and body of an answer, or undefined when it does not have that form

Facts:
- The answer is Markdown and deliberately not JSON, since escaping would break formulas and code
- The expected form is a `# ` title line, a summary line and a non-empty body

## Directory

- [`genai-host/src/zettelkasten/`](../zettelkasten.md)

## Imports

- [`genai-host/src/zettelkasten/store.ts`](store.ts.md)

## Imported by

- [`genai-host/src/tools/zettelkasten.ts`](../tools/zettelkasten.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`noteIn`](#interface-noteIn) | function | ×1 | ×1 | The note in the model's answer, undefined when it does not start with a title or holds nothing below its summary. | `genai-host/src/zettelkasten/writeRequest.ts:45-50` |
| [`writeRequest`](#interface-writeRequest) | function | ×1 | ×1 |  | `genai-host/src/zettelkasten/writeRequest.ts:11-42` |
| [`NoteRequest`](#interface-NoteRequest) | type | ×0 | ×0 | `others`: the names of the notes there are. | `genai-host/src/zettelkasten/writeRequest.ts:9` |

<a id="interface-noteIn"></a>

**`noteIn`** · `genai-host/src/zettelkasten/writeRequest.ts:45-50` · function · ×1 files · ×1 uses

```ts
export function noteIn(answer: string): NoteText | undefined
```

The note in the model's answer, undefined when it does not start with a title or holds nothing below its summary.

<a id="interface-writeRequest"></a>

**`writeRequest`** · `genai-host/src/zettelkasten/writeRequest.ts:11-42` · function · ×1 files · ×1 uses

```ts
export function writeRequest({ topic, focus, others }: NoteRequest): string
```

<a id="interface-NoteRequest"></a>

**`NoteRequest`** · `genai-host/src/zettelkasten/writeRequest.ts:9` · type · ×0 files · ×0 uses

```ts
export type NoteRequest
```

`others`: the names of the notes there are.
