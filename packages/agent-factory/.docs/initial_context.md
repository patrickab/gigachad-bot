# Initial context: what each agent starts with of the map

An agent of the factory starts with parts of the repository's map, chosen by whoever hands it the work, so that it need not search for what that one already knows. Read this before changing what a brief holds, who names it or the `reads` field.

## Levels

The levels of a view are repo-map's: [Views of the map](../../memory-store/ts/repo_map/README.md#views-of-the-map).

| Level | A file or folder shows | In a brief |
|---|---|---|
| short | one line; a folder also one line per own file | the lines for a named folder's other files |
| reduced | all written text, no imports, interfaces or file list | every named path |
| full | reduced plus imports and interfaces | only where `reads` says `full: true` |

The **index**, one line per folder of the whole repository without files, is no level and stands in every start below.

## What each role starts with, beside the index

| Role | Views | Who chooses |
|---|---|---|
| architect | every folder of the map reduced, without lines for files | nobody |
| orchestrator | the goal's `reads`; without any, the folders the goal's text and findings name | architect, else the goal's text |
| coder, documenter | the folder of each path in the task's `files` and, for a file of the map, the file; then the task's `reads` | orchestrator or supervisor |
| scout | the folders in `writes`, then `params.reads` | whoever starts it |
| reviewer | the changed paths, as a coder's `files`; then [who uses the changed exports](#a-reviewers-users-and-tests) | the diff |

- **A named folder** is its reduced view and one line for each own file that has no view of its own in the same brief
- **A named file** is its reduced view, nothing about its folder
- **A path of `files`** brings the nearest folder of the map, so a folder the task creates counts as its existing parent
- **Ceiling**: above about 150,000 tokens of index and views, the views that do not fit are short (a shortened file is a line of its folder where that is shown), and the brief says how many
  - Room goes to `full: true` views first, then folders, then files; the architect's views and the reviewer's users and tests stand outside the ceiling
- **Nothing named**: the index alone. A lone task (`tasks.start`) takes neither `files` nor `reads`, so its coder starts so
- **A goal without `reads`**
  - Folders its text names, also a file's folder
  - With findings named by number that have files as evidence: the folders named outside `Constraints`, then those of the evidence, within about 6,000 tokens
- **Where it stands**
  - The first message, for coder, documenter, scout and reviewer
  - Orchestrator: index in the system prompt, views in the first message
  - Architect: both in the system prompt, because its map is far above the 50 KB at which the read tool cuts a file
- **Which tree**: views are rendered at the agent's start from the commit of its own folder, not from the wave's base
  - Orchestrator: the tip of the wave's branch
  - Scout: the commit of its declaration
- **A map that cannot be read** never fails a launch: the brief names the error

## Naming views in a handover

`files` is what a task changes; `reads` is what else the receiver should know. A coder gets both, and a path in both is shown once. There is no third list.

| Handover | Field | Receiver |
|---|---|---|
| `architect_done` | `specifications[].reads` | the goal's orchestrator, once the plan is approved |
| `waves.start`, `waves.add`, `tasks.update` | a task's `reads` | its coder |
| `scouts.start`, `spawn_subagent` | `params.reads` | the scout |

- **Entry**: `{ path, full? }` (schema: `agents/contracts/shapes.ts`)
  - `path` is repository-relative; it is a folder when it ends in `/` or the tree holds a folder there, the root is `./`
  - `full: true` gives the full view; where the same path is also asked reduced, full wins
  - A test file or test folder shows its test view; an existing path the map leaves out shows as unknown
- **Refused** (`invalid`): a blank or repeated path
- **A path that does not exist** is accepted and counts as new
  - The caller reads it back: `newPaths` in the answers of `waves.start`, `waves.add`, `tasks.update` and the scout starts, a sentence in the accepted `architect_done`
  - The receiver's brief says that it does not exist yet at that commit; a missing path of `files` still brings its folder
- **`tasks.update`** changes `reads` only while the task is pending; `[]` removes them
- **A goal's orchestrator** gets `reads` only from the architect: `waves.start` has none for the wave itself

A task of `waves.add`:

```json
{
  "key": "retry-limit",
  "title": "fix(factory): a retry respects the round limit",
  "files": ["packages/agent-factory/src/task/launch.ts", "packages/agent-factory/src/task/retry-limit.ts"],
  "reads": [
    { "path": "packages/agent-factory/src/wave/" },
    { "path": "packages/agent-factory/src/task/state.ts", "full": true }
  ]
}
```

With `retry-limit.ts` not yet written, its coder starts with:

- the index
- `src/task/` reduced, with one line for each file it has no view of
- `launch.ts` and `src/wave/` reduced, `state.ts` in full

and the caller's answer lists `retry-limit.ts` in `newPaths`.

## A reviewer's users and tests

- For each export whose lines the diff changes or removes: its users and tests **outside the diff**, as at the diff's base (also the line numbers)
  - The base still knows the users of removed and renamed exports
  - A file that only hands the export on counts as a user
- Nothing to show: no section. A failure to compute it is named in the brief and never fails the review

## Loading more

What a brief holds is a beginning. Agents load further views with `map_read`; what their prompts say about which to load (such as an orchestrator loading mostly reduced views) is guidance, not a rule (`protocol/map.md`). What a brief delivered and what an agent read are logged, for [the analysis of context](../../../skills/analyze-factory/sections/context.md).

## Where the code lies

| What | Where (below `packages/agent-factory/`) |
|---|---|
| Views per role, as text | `src/agents/context-map.ts` |
| A reviewer's users and tests | `src/agents/changed-exports.ts` |
| Checks of `reads`, new paths | `src/agents/reads.ts` |
| Parts of each role's start and their order | `src/agents/agent-roles.ts`, `src/agents/context-launcher.ts` |
| Log of delivered and read views | `src/agents/map-use.ts` |
| The `reads` schema | `agents/contracts/shapes.ts` (repository root) |
| Views, levels and their rendering | `packages/memory-store/ts/repo_map/` (repository root) |

`factory map.agentView` shows the index and each folder's view with its size in tokens, for orchestrator, coder, documenter, reviewer and scout.
