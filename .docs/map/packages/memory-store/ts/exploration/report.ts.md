# `packages/memory-store/ts/exploration/report.ts`

Renders the findings of a repository search as a Markdown report: confirmed ones in full, rejected ones in one line.

The report is what people plan work from. Findings about the code are ordered by impact and area; findings about a boundary between folders and errors in the repository's map stand in sections of their own. The overview is the short form, one line per finding by phase.

Consumes:
- Findings in the order they were added, with texts written by models and therefore untrusted as Markdown
- The record rules' decision whether a finding is resolved

Provides:
- A Markdown text in which one finding's headings, code fences or raw HTML cannot spill into the next
- Open findings by default, resolved ones too on request, each with its outcome, commit, date and reason
- Counts of unresolved and resolved findings per category, also used by the role tools' list

Invariants:
- Multi-line texts stand in a block quote, whose end closes what was opened inside it
- `<` outside code is escaped, since raw HTML such as an open comment ignores the end of a block quote
- Escaping uses entities, not backslashes: a backslash already in the text would cancel an added one

Facts:
- Proposed and duplicate findings appear in the counts at the top and nowhere else
- The counts cover resolved findings also when they are hidden
- Code fences are moved to the start of their line, so that a surrounding list cannot end them early
- A code span holding a pipe is escaped as prose, because a table splits its cells there
- A link whose target is not plain and complete is escaped, since a backtick in it would shift later code spans
- Folders are compared with separators sorting before name characters, so a folder comes right before those inside it
- A proposed change, expected gain and added complexity are printed where they exist, which is on findings stored in the old format
- A command's input and output stand as code behind a fence longer than any backtick run inside them
- Categories outside those of an exploration come after them, by name

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/exploration/records.ts`](records.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`kindCounts`](#interface-kindCounts) | function | ×1 | ×1 | One line per kind among `counted`: how many are unresolved and resolved, judged by all `findings` of the exploration.… | `packages/memory-store/ts/exploration/report.ts:92-101` |
| [`overviewMarkdown`](#interface-overviewMarkdown) | function | ×1 | ×1 | The findings of `exploration` by phase: what is open to decide on, what waits for a judge, what was settled or closed;… | `packages/memory-store/ts/exploration/report.ts:239-268` |
| [`reportMarkdown`](#interface-reportMarkdown) | function | ×1 | ×1 | The report of `exploration` over `findings`, given in the order they were added; `all` shows the resolved ones too. | `packages/memory-store/ts/exploration/report.ts:194-209` |

<a id="interface-kindCounts"></a>

**`kindCounts`** · `packages/memory-store/ts/exploration/report.ts:92-101` · function · ×1 files · ×1 uses

```ts
export function kindCounts(counted: readonly Finding[], findings: readonly Finding[], { showsConfirmed = false } = {}): string[]
```

One line per kind among `counted`: how many are unresolved and resolved, judged by all `findings` of the exploration.
With `showsConfirmed` also how many of the unresolved ones are confirmed, which are the open findings.

<a id="interface-overviewMarkdown"></a>

**`overviewMarkdown`** · `packages/memory-store/ts/exploration/report.ts:239-268` · function · ×1 files · ×1 uses

```ts
export function overviewMarkdown(exploration: Exploration, findings: readonly Finding[], { sessions }: { sessions?: readonly string[] } = {}): string
```

The findings of `exploration` by phase: what is open to decide on, what waits for a judge, what was settled or closed; with `sessions` only what these recorded.

<a id="interface-reportMarkdown"></a>

**`reportMarkdown`** · `packages/memory-store/ts/exploration/report.ts:194-209` · function · ×1 files · ×1 uses

```ts
export function reportMarkdown(exploration: Exploration, findings: readonly Finding[], { all = false } = {}): string
```

The report of `exploration` over `findings`, given in the order they were added; `all` shows the resolved ones too.
