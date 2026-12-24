# `src/frontend/features/conversation/tools/terminalText.ts`

Coloured terminal text of a tool's output, as data: the lines and, per line, its spans.

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imported by

- [`src/frontend/features/conversation/tools/DiffView.tsx`](DiffView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TerminalLine`](#interface-TerminalLine) | type | ×1 | ×1 | A line whose spans the output's ANSI colours set, or plain text still to be coloured by meaning. | `src/frontend/features/conversation/tools/terminalText.ts:22` |
| [`isDiffOutput`](#interface-isDiffOutput) | function | ×1 | ×1 | Whether an output is a unified diff, whose added and removed lines are coloured whole. | `src/frontend/features/conversation/tools/terminalText.ts:106-108` |
| [`meaningSpans`](#interface-meaningSpans) | function | ×1 | ×1 | `line` coloured by what its parts mean. | `src/frontend/features/conversation/tools/terminalText.ts:111-130` |
| [`terminalLines`](#interface-terminalLines) | function | ×1 | ×1 | The lines of `text`; a line rewritten with carriage returns (a progress bar) keeps its last state. | `src/frontend/features/conversation/tools/terminalText.ts:34-50` |
| [`TerminalSpan`](#interface-TerminalSpan) | interface | ×0 | ×0 |  | `src/frontend/features/conversation/tools/terminalText.ts:10-19` |
| [`TerminalTone`](#interface-TerminalTone) | type | ×0 | ×0 | Coloured terminal text of a tool's output, as data: the lines and, per line, its spans. | `src/frontend/features/conversation/tools/terminalText.ts:8` |

<a id="interface-TerminalLine"></a>

**`TerminalLine`** · `src/frontend/features/conversation/tools/terminalText.ts:22` · type · ×1 files · ×1 uses

```ts
export type TerminalLine
```

A line whose spans the output's ANSI colours set, or plain text still to be coloured by meaning.

<a id="interface-isDiffOutput"></a>

**`isDiffOutput`** · `src/frontend/features/conversation/tools/terminalText.ts:106-108` · function · ×1 files · ×1 uses

```ts
export function isDiffOutput(text: string): boolean
```

Whether an output is a unified diff, whose added and removed lines are coloured whole.

<a id="interface-meaningSpans"></a>

**`meaningSpans`** · `src/frontend/features/conversation/tools/terminalText.ts:111-130` · function · ×1 files · ×1 uses

```ts
export function meaningSpans(line: string, isDiff = false): TerminalSpan[]
```

`line` coloured by what its parts mean.

<a id="interface-terminalLines"></a>

**`terminalLines`** · `src/frontend/features/conversation/tools/terminalText.ts:34-50` · function · ×1 files · ×1 uses

```ts
export function terminalLines(text: string): TerminalLine[]
```

The lines of `text`; a line rewritten with carriage returns (a progress bar) keeps its last state.

<a id="interface-TerminalSpan"></a>

**`TerminalSpan`** · `src/frontend/features/conversation/tools/terminalText.ts:10-19` · interface · ×0 files · ×0 uses

```ts
export interface TerminalSpan
```

<a id="interface-TerminalTone"></a>

**`TerminalTone`** · `src/frontend/features/conversation/tools/terminalText.ts:8` · type · ×0 files · ×0 uses

```ts
export type TerminalTone
```

Coloured terminal text of a tool's output, as data: the lines and, per line, its spans.

- An output with ANSI colours keeps exactly those; any other output is coloured by meaning (errors, passes, warnings,
  paths, numbers, the lines of a `git diff`)
- Colours by meaning are found per line on demand (`meaningSpans`), so a long output costs only its shown lines
