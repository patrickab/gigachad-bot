# `src/frontend/features/conversation/tools/terminalText.ts`

Turns a tool's text output into coloured spans, by its terminal colour codes or by what the words mean.

Consumes:
- Raw tool output with ANSI escape sequences and carriage returns

Provides:
- Lines with ANSI colours become styled spans without background colours; other escape sequences are removed
- A line rewritten with carriage returns keeps its last state
- Plain lines can be coloured by meaning: errors, passes, warnings, paths, URLs, numbers, or as a diff

Facts:
- ANSI colours anywhere in the text make all its lines spans; without any, lines stay strings for colouring by meaning
- Meaning alternatives are ordered: the first that matches at a place wins, so `0 errors` is dimmed, not red
- Colouring by meaning leaves lines over 2000 characters plain, for cost

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imported by

- [`src/frontend/features/conversation/tools/DiffView.tsx`](DiffView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TerminalLine`](#interface-TerminalLine) | type | ×1 | ×1 | Spans set by ANSI colours, or plain text still to be coloured by meaning. | `src/frontend/features/conversation/tools/terminalText.ts:16` |
| [`isDiffOutput`](#interface-isDiffOutput) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/terminalText.ts:99-101` |
| [`meaningSpans`](#interface-meaningSpans) | function | ×1 | ×1 |  | `src/frontend/features/conversation/tools/terminalText.ts:103-122` |
| [`terminalLines`](#interface-terminalLines) | function | ×1 | ×1 | The lines of `text`; a line rewritten with carriage returns (a progress bar) keeps its last state. | `src/frontend/features/conversation/tools/terminalText.ts:28-44` |
| [`TerminalSpan`](#interface-TerminalSpan) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/tools/terminalText.ts:4-13` |
| [`TerminalTone`](#interface-TerminalTone) | type | ×0 | ×0 | A tool's output as coloured lines: by its ANSI colours when it has any, else by meaning (errors, passes, paths, diffs). | `src/frontend/features/conversation/tools/terminalText.ts:2` |

<a id="interface-TerminalLine"></a>

**`TerminalLine`** · `src/frontend/features/conversation/tools/terminalText.ts:16` · type · ×1 files · ×1 uses

```ts
export type TerminalLine
```

Spans set by ANSI colours, or plain text still to be coloured by meaning.

<a id="interface-isDiffOutput"></a>

**`isDiffOutput`** · `src/frontend/features/conversation/tools/terminalText.ts:99-101` · function · ×1 files · ×1 uses

```ts
export function isDiffOutput(text: string): boolean
```

<a id="interface-meaningSpans"></a>

**`meaningSpans`** · `src/frontend/features/conversation/tools/terminalText.ts:103-122` · function · ×1 files · ×1 uses

```ts
export function meaningSpans(line: string, isDiff = false): TerminalSpan[]
```

<a id="interface-terminalLines"></a>

**`terminalLines`** · `src/frontend/features/conversation/tools/terminalText.ts:28-44` · function · ×1 files · ×1 uses

```ts
export function terminalLines(text: string): TerminalLine[]
```

The lines of `text`; a line rewritten with carriage returns (a progress bar) keeps its last state.

<a id="interface-TerminalSpan"></a>

**`TerminalSpan`** · `src/frontend/features/conversation/tools/terminalText.ts:4-13` · interface · ×0 files · ×0 uses

```ts
export interface TerminalSpan
```

<a id="interface-TerminalTone"></a>

**`TerminalTone`** · `src/frontend/features/conversation/tools/terminalText.ts:2` · type · ×0 files · ×0 uses

```ts
export type TerminalTone
```

A tool's output as coloured lines: by its ANSI colours when it has any, else by meaning (errors, passes, paths, diffs).
