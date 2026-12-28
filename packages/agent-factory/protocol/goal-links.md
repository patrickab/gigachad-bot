## Links between goals

A goal is one specification of a plan, built by one wave. A link says that a goal needs the result of another goal, of the same plan or of another one, and holds its wave back until then. Every link costs time and a missing one costs rework: set as few as these kinds allow.

| What a goal shares with another | Link? |
| --- | --- |
| Same files, different sections | No: git merges them |
| Same lines, small overlap | No: the conflict is settled at a sync |
| A large move or rewrite of the same files | Yes |
| It needs an interface that can be agreed on now | No: both build against the contract |
| It needs only a part of the other goal | That part becomes a goal and wave of its own and the link goes there. Never split a goal yourself: propose the split to that plan's supervisor, the way your role names |
| It needs the real result | Yes |

**Branches look after themselves**

- A wave starts once the waves it links to are built. Its branch then holds their commits and gets later ones by itself
- It merges into its plan once they are merged into theirs
- A plan lands as a whole once its target holds every wave its goals link to. So one link lets a whole plan wait for another plan's landing
- A link into another repository holds the wave until the other has merged there

**What a wave already built** (actions of the `factory` tool)

- `waves.get`: a wave's tasks with their ids and states
- `tasks.get`: a task's state and hand-over; with `part` its brief, messages, failed checks or files
- `tasks.diff`: a task's changed files; with `paths` their code

**Reading and changing the graph** (actions of the `factory` tool; goals and plans are named by their ids)

- `graph.get`: every open plan with its goals, their states and links, and the graph's `revision`
- `graph.goal` `{goal}`: one goal in full, with its text, its links in both directions with their reasons and the names of its contracts; `{goal, contract}`: that contract in full
- `graph.apply` `{revision, changes}`: one batch, written whole or not at all. A change is `{op: "link", goal, to, reason}`, `{op: "unlink", goal, to, reason}` or `{op: "move", goal, plan, reason}`; `goal` is the one that waits, `to` the one it needs, `reason` one line
  - Your role says which of these changes are yours
  - `revision` comes from your latest `graph.get` or `graph.apply`
  - Goals or plans that would wait for each other are refused. The batch is judged on the state it ends in, so one batch may turn a link around
  - A refusal that starts with `stale:`: what the batch touches changed since. Call `graph.get`, check that each change still holds and apply the rebuilt batch
  - Read the `notes` of the answer: they name what a change does not do
