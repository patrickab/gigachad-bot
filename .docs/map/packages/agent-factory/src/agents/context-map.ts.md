# `packages/agent-factory/src/agents/context-map.ts`

Renders the parts of the repository map that go into an agent's first context, chosen by its files, reads or goal.

Agents start with an index of the repository and views of what their work concerns, so they need not explore first. Task-driven roles (coder, documenter, reviewer, scout) get their task's files and reads, the orchestrator gets what its goal's reads or text name, and the architect gets every directory. It also answers what a role's launch may see of the map, for inspection.

Consumes:
- The repository map read at a given commit, else at HEAD of the folder
- The `reads` of a start: paths the receiver should know, each in the reduced view or with `full` the full one
- The git tree of that commit, to tell directories from files and which paths do not exist yet
- The exploration findings a goal names by number, for the files of their evidence: from the findings log the goal names, else from those reported in the repository
- The owner's note-writing instructions, read apart from the map

Provides:
- The map inputs of a launch context, with each view delivered, its level and state, for the map-use log; the index and the lines for files count as no delivery
- Every launch map holds the index of directories; with nothing named it holds that alone
- A named directory shows as its reduced view plus one line per own file that has no view of its own beside it; a named file shows as its reduced view
- A task map shows per task file its directory and, when the map holds it, the file, then the `reads`
- A goal map with `reads` shows those alone, without any view the goal's text or findings name
- A goal map without `reads` shows the directories the goal names outside its Constraints sections, then those named only there
- For a goal without `reads` that names findings with file evidence: the directories named outside Constraints, then the evidence's, most findings first, within 6000 estimated tokens
- The architect's whole map: the reduced view of every directory, without lines for files and without a ceiling
- Task and goal maps stay under about 150000 estimated tokens of index, views and new-path lines: views that do not fit show short, and the map says how many
- A line per `reads` path that does not exist yet at the commit
- Whether a goal names any mapped directory, which the choice of the orchestrator's model tier depends on
- The ids of the findings a text names by number, which the check of a coder's hand-over also uses on a task's request

Invariants:
- An unreadable map or unreadable instructions never fail a launch: the part names the error
- An unreadable findings log never fails a launch: the goal is treated as naming no findings
- The text for an unreadable map names no tool: not every role can read the map with one
- A path asked for twice shows once, in the full view when any request asks for it
- Whether a goal names a directory is decided by the path rule that chooses the views, Constraints sections included

Facts:
- Above the ceiling, room goes to full views first, then directories, then files; a shortened file whose directory is shown becomes one of that directory's lines and counts as no delivery
- The findings token budget drops the first view that exceeds it and all after it without notice, directories the goal names too
- Whether a goal names a directory ignores findings and `reads`: a goal with findings and no path gets evidence views yet counts as naming none
- The inspection view has no file views, `reads`, findings budget or ceiling, so it shows only what a directory named alone looks like
- A finding is named as `finding-<n>`, or as `finding` or `findings` followed by numbers on the same line; words ending in a colon may stand between if they hold no digit, `.`, `;` or line break
- Ranges are not read: in `findings 2-4` neither number names a finding
- The index in a launch context lists directories only
- A task map carries the owner's note-writing instructions whenever there are any, but of its receivers only the scout's role declares them
- In a goal only tokens holding a `/` count as paths, so a top-level directory named without a slash is not found
- A task file that does not exist yet falls back to its nearest mapped ancestor
- Task files and `reads` are judged by the commit's tree, not the disk, so uncommitted new files read as not existing

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](map-use.ts.md)
- [`packages/agent-factory/src/agents/reads.ts`](reads.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-map.ts`](../actions/actions-map.ts.md)
- [`packages/agent-factory/src/agents/changed-exports.ts`](changed-exports.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/task/coder-hand-over.ts`](../task/coder-hand-over.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deliveredUses`](#interface-deliveredUses) | function | ×6 | ×6 | The `delivered` lines of a launch context's map, for `recordMapUse`. | `packages/agent-factory/src/agents/context-map.ts:60-62` |
| [`taskMap`](#interface-taskMap) | function | ×4 | ×4 | The map of a task's `files` (repository-relative files or directories) and `reads`, and the writer instructions. | `packages/agent-factory/src/agents/context-map.ts:228-232` |
| [`MapContext`](#interface-MapContext) | type | ×2 | ×4 | The map parts of a launch context and the views they hold. | `packages/agent-factory/src/agents/context-map.ts:45` |
| [`agentMapView`](#interface-agentMapView) | function | ×1 | ×1 | What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of directories) and… | `packages/agent-factory/src/agents/context-map.ts:276-293` |
| [`goalMap`](#interface-goalMap) | function | ×1 | ×1 | The map of a goal: the index and the views of its `reads`, without any those `goalViews` chooses by its text. | `packages/agent-factory/src/agents/context-map.ts:373-383` |
| [`goalNamesMapDirectory`](#interface-goalNamesMapDirectory) | function | ×1 | ×1 | Whether `goal` names a file or directory of the map, so its text alone gives `goalMap` views to start from; false when… | `packages/agent-factory/src/agents/context-map.ts:389-396` |
| [`namedFindingIds`](#interface-namedFindingIds) | function | ×1 | ×1 | The ids (`finding-7`) of the findings of a findings log that `text` names by number. | `packages/agent-factory/src/agents/context-map.ts:323-326` |
| [`wholeMap`](#interface-wholeMap) | function | ×1 | ×1 | The map of the whole repository: the index and the reduced view of every directory, without lines for files. | `packages/agent-factory/src/agents/context-map.ts:253-262` |

<a id="interface-deliveredUses"></a>

**`deliveredUses`** · `packages/agent-factory/src/agents/context-map.ts:60-62` · function · ×6 files · ×6 uses

```ts
export function deliveredUses(delivered: readonly MapUseTarget[], user: MapUser): MapUse[]
```

The `delivered` lines of a launch context's map, for `recordMapUse`.

<a id="interface-taskMap"></a>

**`taskMap`** · `packages/agent-factory/src/agents/context-map.ts:228-232` · function · ×4 files · ×4 uses

```ts
export async function taskMap(dir: string, files: readonly string[], options: { reads?: Reads; commit?: string } = {}): Promise<MapContext>
```

The map of a task's `files` (repository-relative files or directories) and `reads`, and the writer instructions.
- The directory of one of `files`: itself or, for a file, the one that holds it; then its nearest ancestor that is a
  directory of the map, so a folder the task creates counts as its existing parent

<a id="interface-MapContext"></a>

**`MapContext`** · `packages/agent-factory/src/agents/context-map.ts:45` · type · ×2 files · ×4 uses

```ts
export type MapContext
```

The map parts of a launch context and the views they hold.

<a id="interface-agentMapView"></a>

**`agentMapView`** · `packages/agent-factory/src/agents/context-map.ts:276-293` · function · ×1 files · ×1 uses

```ts
export async function agentMapView(dir: string, role: MapViewRole): Promise<MapAgentView>
```

What a launch of `role` sees of the map at HEAD: the parts every launch holds (`always`: the index of
directories) and one part per directory a goal or task may name (`on-demand`), each rendered exactly as `taskMap` and
`goalMap` render a directory named alone.
- A map that cannot be read answers no parts and a `note` naming the error

<a id="interface-goalMap"></a>

**`goalMap`** · `packages/agent-factory/src/agents/context-map.ts:373-383` · function · ×1 files · ×1 uses

```ts
export async function goalMap(dir: string, goal: string, { reads = [], commit }: { reads?: Reads; commit?: string } = {}): Promise<MapContext>
```

The map of a goal: the index and the views of its `reads`, without any those `goalViews` chooses by its text.

<a id="interface-goalNamesMapDirectory"></a>

**`goalNamesMapDirectory`** · `packages/agent-factory/src/agents/context-map.ts:389-396` · function · ×1 files · ×1 uses

```ts
export async function goalNamesMapDirectory(dir: string, goal: string, commit?: string): Promise<boolean>
```

Whether `goal` names a file or directory of the map, so its text alone gives `goalMap` views to start from; false when
the map cannot be read, as `goalMap` then gives none.

<a id="interface-namedFindingIds"></a>

**`namedFindingIds`** · `packages/agent-factory/src/agents/context-map.ts:323-326` · function · ×1 files · ×1 uses

```ts
export function namedFindingIds(text: string): Set<string>
```

The ids (`finding-7`) of the findings of a findings log that `text` names by number.

<a id="interface-wholeMap"></a>

**`wholeMap`** · `packages/agent-factory/src/agents/context-map.ts:253-262` · function · ×1 files · ×1 uses

```ts
export async function wholeMap(dir: string, commit?: string): Promise<MapContext>
```

The map of the whole repository: the index and the reduced view of every directory, without lines for files.
