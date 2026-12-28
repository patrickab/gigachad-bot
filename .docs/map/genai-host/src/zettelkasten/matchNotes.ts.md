# `genai-host/src/zettelkasten/matchNotes.ts`

A separate program that matches notes against search terms, so a runaway search expression cannot block genai-host.

Consumes:
- A `MatchRequest` on stdin

Provides:
- A `MatchAnswer` on stdout: the positions of the matching notes, or that an expression runs away

Invariants:
- It is a program: importing anything but its types runs it and waits for stdin

Facts:
- store.ts kills it after 2 seconds, since nothing but the end of the process stops a runaway regular expression

## Directory

- [`genai-host/src/zettelkasten/`](../zettelkasten.md)

## Imported by

- [`genai-host/src/zettelkasten/store.ts`](store.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MatchAnswer`](#interface-MatchAnswer) | type | ×1 | ×1 | The positions in `notes` of those that match every term, those that do so in their head alone first. | `genai-host/src/zettelkasten/matchNotes.ts:6` |
| [`MatchRequest`](#interface-MatchRequest) | type | ×1 | ×1 | `head` is what a match in counts more than one in `rest`. | `genai-host/src/zettelkasten/matchNotes.ts:4` |

<a id="interface-MatchAnswer"></a>

**`MatchAnswer`** · `genai-host/src/zettelkasten/matchNotes.ts:6` · type · ×1 files · ×1 uses

```ts
export type MatchAnswer
```

The positions in `notes` of those that match every term, those that do so in their head alone first.

<a id="interface-MatchRequest"></a>

**`MatchRequest`** · `genai-host/src/zettelkasten/matchNotes.ts:4` · type · ×1 files · ×1 uses

```ts
export type MatchRequest
```

`head` is what a match in counts more than one in `rest`.
