# `packages/memory-store/ts/exploration/report.ts`

Renders the findings of a repository search as a Markdown report and as a short overview to decide from.

The report is what people plan work from: confirmed findings in full, ordered by impact and area, rejected ones in one line; findings about a boundary between folders and errors in the repository's map stand in sections of their own. The overview lists findings by phase. Both show an explanation where there is one, who closed a finding and why, and that a finding could not be explained.

Consumes:
- Findings in the order they were added, with texts written by models and therefore untrusted as Markdown
- The record rules' decision whether a finding is resolved or due for a check
- The explainer's decision whether it closed a finding or could not explain one

Provides:
- A Markdown text in which one finding's headings, code fences or raw HTML cannot spill into the next
- Open findings by default, resolved ones too on request, each with its outcome, closer, commit, date and reason
- An overview whose closed section includes what the explainer rejected as not real
- Counts of unresolved and resolved findings per category, also used by the finder tool's list
- The order of categories and of findings by gain and complexity, which the Findings panel reuses

Invariants:
- Multi-line texts stand in a block quote, whose end closes what was opened inside it
- `<` outside code is escaped, since raw HTML such as an open comment ignores the end of a block quote
- Escaping uses entities, not backslashes: a backslash already in the text would cancel an added one

Facts:
- Whether an explanation failed is asked as if the finding were in the `reported` log, since this file is not given the log's path
- A failure note stands on open findings of critical or high impact with two failures: in the overview also on unchecked ones, in the report only on confirmed ones
- Proposed and duplicate findings appear in the report's counts and nowhere else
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

- [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md)
- [`packages/memory-store/ts/exploration/records.ts`](records.ts.md)
- [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md)
- [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`byPriority`](#interface-byPriority) | function | ×1 | ×1 | The most valuable of one impact first: the higher gain, then the lower complexity; one not assessed comes last. | `packages/memory-store/ts/exploration/report.ts:279-283` |
| [`categoriesOf`](#interface-categoriesOf) | function | ×1 | ×1 | The categories `findings` have: those of an exploration in their order, then all others by name. | `packages/memory-store/ts/exploration/report.ts:117-122` |
| [`categoryCounts`](#interface-categoryCounts) | function | ×1 | ×1 | One line per category among `counted`: how many are unresolved and resolved, judged by all `findings` of the… | `packages/memory-store/ts/exploration/report.ts:128-136` |
| [`overviewMarkdown`](#interface-overviewMarkdown) | function | ×1 | ×1 | The findings of `exploration` by phase: what is open to decide on, what is not checked yet, what was closed or settled;… | `packages/memory-store/ts/exploration/report.ts:319-355` |
| [`reportMarkdown`](#interface-reportMarkdown) | function | ×1 | ×1 | The report of `exploration` over `findings`, given in the order they were added; `all` shows the resolved ones too. | `packages/memory-store/ts/exploration/report.ts:261-276` |

<a id="interface-byPriority"></a>

**`byPriority`** · `packages/memory-store/ts/exploration/report.ts:279-283` · function · ×1 files · ×1 uses

```ts
export function byPriority(left: Finding, right: Finding): number
```

The most valuable of one impact first: the higher gain, then the lower complexity; one not assessed comes last.

<a id="interface-categoriesOf"></a>

**`categoriesOf`** · `packages/memory-store/ts/exploration/report.ts:117-122` · function · ×1 files · ×1 uses

```ts
export function categoriesOf(findings: readonly Finding[]): string[]
```

The categories `findings` have: those of an exploration in their order, then all others by name.

<a id="interface-categoryCounts"></a>

**`categoryCounts`** · `packages/memory-store/ts/exploration/report.ts:128-136` · function · ×1 files · ×1 uses

```ts
export function categoryCounts(counted: readonly Finding[], findings: readonly Finding[], { showsConfirmed = false } = {}): string[]
```

One line per category among `counted`: how many are unresolved and resolved, judged by all `findings` of the exploration.
With `showsConfirmed` also how many of the unresolved ones are confirmed, which are the open findings.

<a id="interface-overviewMarkdown"></a>

**`overviewMarkdown`** · `packages/memory-store/ts/exploration/report.ts:319-355` · function · ×1 files · ×1 uses

```ts
export function overviewMarkdown(exploration: Exploration, findings: readonly Finding[], { sessions }: { sessions?: readonly string[] } = {}): string
```

The findings of `exploration` by phase: what is open to decide on, what is not checked yet, what was closed or settled; with `sessions` only what these recorded or saw again.

<a id="interface-reportMarkdown"></a>

**`reportMarkdown`** · `packages/memory-store/ts/exploration/report.ts:261-276` · function · ×1 files · ×1 uses

```ts
export function reportMarkdown(exploration: Exploration, findings: readonly Finding[], { all = false } = {}): string
```

The report of `exploration` over `findings`, given in the order they were added; `all` shows the resolved ones too.
