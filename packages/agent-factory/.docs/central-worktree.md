# Central branches and central worktrees

Where work collects before it lands, in which folder it happens, and how it stays up to date.
Read it before you change `src/central-worktree/` or `src/workspace/`, or work with the `workspaces.*` actions.

- **When waves and plans start, sync, merge and land**: [planning](planning.md)
- **How a landing takes its turn on the target**: [`merge-queue`](../../merge-queue/README.md)
- **What holds for every landing and for uncommitted work**: [README, "Invariants every step keeps"](../README.md#invariants-every-step-keeps)

## Big picture

```mermaid
flowchart TB
  T[("Target branch<br/>e.g. master")]
  T -. sync .-> P[("Plan's<br/>central branch")]
  T -. sync .-> S[("Workspace's<br/>central branch")]
  T -. sync .-> L["Task worktree<br/>of a lone task"]
  P -. sync .-> W[("Wave's<br/>central branch")]
  W -. sync .-> K["Task worktrees<br/>one per coder"]
  K -- merge --> W
  W -- lands --> P
  P -- lands --> T
  S -- lands --> T
  L -- merges --> T
```

- A **central branch** forks from a target, collects work and lands on that target as a whole. So the target never holds half of it
- Its **target** is a branch of the repository or another central branch. That is how a wave lands on its plan. A wave without a plan lands on the repository's branch, and a workspace can also be opened on a plan's branch
- A **central worktree** is the folder where a central branch is checked out. Not every central branch has one
- A **sync** brings what is new on the target back down, so that conflicts show early and small

There are three kinds, `CentralKind` in the code:

| Kind | Collects | Who writes | Central worktree |
|---|---|---|---|
| **plan** | the plan's waves | nobody: only merges move the branch | a folder of its own, in which the plan lands |
| **wave** | the wave's tasks | nobody: only merges move the branch | none; preparing its review and landing it lease a pi-slot for that time |
| **workspace** (`chat` in the code) | the edits of one chat | the chat's agents, directly | a pi-slot kept for it until it ends |

## Task worktrees

A **task worktree** is one coder's own copy, on the task's branch. It is no central branch: it holds one piece of work and nobody builds on it.

- **In a wave** it merges into the wave's central branch. Coders of a wave therefore never write in the same folder, and get each other's merged work by a sync
- **A lone task**, one outside a wave, merges into the target directly
- **It lands as one commit**, rebased onto its target. Central branches of plans and waves are never rewritten, because others already hold their commits ([what the target gets](#what-a-landing-leaves-on-a-target))

## Keeping up to date

One shared run serves plans, waves and workspaces. When a branch moves, it brings the news to everything that builds on it, each branch after all it builds on. What plans and waves take in, when, and what becomes of their conflicts: [planning, "Keeping branches up to date"](planning.md#keeping-branches-up-to-date).

- **Entry points** (`src/central-worktree/sync.ts`): `targetMoved` says that a branch moved or its proof passed, and starts the run (`syncDependents`) detached. Announcements during a run end in one further run
- **Who announces**: every landing of a task, wave or plan, and a passed proof, which a workspace's landing gets from its full run
- **A move the factory did not make**, e.g. a commit or a pull, has to be reported: `workspaces.targetMoved`
- **A merge or a fast-forward, never a rebase**: an agent at work keeps the commits it knows
- **Never while a tool runs**: files must not change under a running command

For the two that somebody works in, only a **green** tip comes in, i.e. a commit that is known to have passed the full checks (`targetGate`):

- **Lone task**: merges its own target between two steps of the coder
  - The coder hears of it when it touches its work, or when it conflicts
- **Workspace**: merges its target while all its agents rest, or between two steps of its own turn
  - Not by itself while another session's turn runs there, a review runs, or changes are staged. What it missed is caught up once it rests
  - On a plan's central branch it follows the plan's target too: that run brings the target into the plan's branch, and the plan's new tip into the workspace as it is
  - Its agent hears of changes to files its work touches or imports, and settles a conflict itself. A conflict with a tip that is not green is told to nobody: that commit may never come in
  - Synced by itself only when its sessions run the factory's Pi extension, which announces their turns. Otherwise the host calls `workspaces.sync` between turns

**Open work is kept**:

- A conflict with uncommitted changes leaves conflict markers in the folder. In a workspace nothing further is merged until they are gone, else the agent would resolve them against an outdated text
- A conflict with the branch's own commits merges nothing: the agent merges the target itself

## What plans, waves and workspaces differ in

Shared code reads each difference from a field of `CentralRules` (`src/central-worktree/central.ts`); what they share is tested per kind in `src/central-worktree/kinds.test.ts`.

| Field | Plan | Wave | Workspace | Reason |
|---|---|---|---|---|
| `checkout` | worktree of its own | none | pinned pi-slot | A workspace's agent writes there and needs installed packages; of a wave only the tasks' worktrees are written. A plan's is no pi-slot only because a change gains nothing a user notices |
| `openWorkAtCleanUp` | refuses the clean-up | none | committed | A workspace's open work is its agent's; nothing should write a plan's worktree, so unknown work there is neither dropped nor committed |
| `syncMergesIn` | the branch | the branch | the worktree | A workspace's worktree holds uncommitted work under a running agent |
| `landsAs` | [clean history](#what-a-landing-leaves-on-a-target) | of a plan: a merge commit; without a plan: clean history | one commit with the uncommitted changes | A target shows no work in between. A plan's branch is worked on by its waves' real commits until it lands itself. A plan or wave lands also when no file differs, as whoever builds on it waits for that |
| `landingGates` | `merge_gates` | `merge_gates` | the gates of a lone task's merge | A user waits for a workspace's landing; the full run after it proves the commit |
| `rendersMap` | every target | the default branch | the default branch | A plan's target is a repository branch its owner named; the others' may be a plan's central branch, where rendered pages would conflict at every sync and the plan's own landing renders once |
| `publishesOn` (push, `hooks.after_land`) | every target | the default branch | the default branch | A plan's target is a repository branch its owner named; the others' may be a plan's central branch, which a landing never pushes or deploys |

Two differences are in no field:

- **A moved target at the landing** (`integrateTarget` in `src/task/prepare-branch.ts`): merged into a plan or wave, whose commits others hold. A workspace's work is one commit by then, which is rebased
- **`factory.yaml` of a landing and what follows it**: a plan's own synced tip's, for a wave and a workspace the target's from before the landing, so an `after_land` they add first runs at the next landing. For a wave the reason is that the target's file parsed, while the one it brings in may not; none is recorded for the others

## What a landing leaves on a target

A target gets a clean history, while the factory's git still sees the landed branch as merged.

| Landing | On the target | Replace ref |
|---|---|---|
| Plan with waves that serve goals | One commit per such wave, in the order they merged, the first on the target's former tip; above them a merge commit of that tip and the last of them | on the merge commit |
| Plan without such a wave | One commit on the former tip | on that commit |
| Wave without a plan | One commit on the former tip | on that commit |
| Wave of a plan, onto the plan's branch | A merge commit of the wave's own commits | none |
| Task without a wave, workspace | One commit | none |

- **A plan's goal commits** (`src/task/landing-commit.ts`, `src/plan/plan-landing.ts`)
  - Each holds the plan's branch right before the next goal's wave merged, with the target's former tip merged in, the branch's lines on conflict. So changes of waves without a goal and syncs are in the goal commit before them, those ahead of the first goal in the first one: a fix can stand in the commit of another goal than the one it repairs
  - A plan that landed before and was reopened gets commits only for the waves this landing covers first
  - A goal without a changed file still gets its commit
  - The topmost commit has the gated tree, plus only the rendered map and the changelog, so no gate runs again
- **Replace ref** (`git replace`): `refs/factory/landed/<landed commit>` names a copy of the commit with the landed branch's tip as a further, last parent
  - Every command the factory runs has `GIT_REPLACE_REF_BASE=refs/factory/landed/` (`commandEnv`, `src/base/run.ts`), so ancestry, merge bases and ranges answer as with a merge commit: a branch that holds the original commits of a landed goal merges the target without a conflict on them
  - The app sets it only where it asks whether a branch is merged into its target (`src/lib/foundation/git_worktree.py`); its other views show the clean history
  - The refs are never pushed: another clone or host sees the clean history alone
- **Merging such a target by hand** into a branch with original commits: run the merge as `GIT_REPLACE_REF_BASE=refs/factory/landed/ git merge <target>`. Without the variable git does not know them as merged and can report conflicts on landed goals
  - Plain `git branch -d` refuses a landed branch for the same reason; `-D` deletes it, and nothing is lost
- **A wave's own commits** stay reachable after its branch is deleted, at `refs/factory/waves/<tag>-<id>`
- **Who made a landed commit**: `landed-commits.jsonl` in the factory's home, one line per commit, for all repositories (`src/base/landed-commits.ts`)
  - It names the plan, waves, goals, orchestrator, coders and original commits; the commit itself says none of this
  - Written after the target moved; a failed write is reported and the landing stands
  - Commits that landed before the record existed have none

## Workspaces

An agent host (gigachad) keeps a **workspace** per thread: a central branch with its central worktree, set up like a lone task's. Its agents edit there directly, without an orchestrator or tasks. What a host reads of it: `WorkspaceView` in `src/answers.ts`. How gigachad uses it: [runbook, "Workspace threads"](../../../.docs/agent-factory.md#workspace-threads).

```mermaid
stateDiagram-v2
  direction LR
  [*] --> open: open
  open --> conflict: sync left a conflict
  conflict --> open: resolved
  open --> reviewing: review
  reviewing --> open: verdict
  open --> landing: land
  landing --> open: refused
  landing --> landed: target moved
  open --> released: release
```

The picture leaves out two things: while a conflict is unresolved, a review or refused landing ends in `conflict` instead of `open`; and `release` is accepted in every state but `landing`.

- **`open`** `{repo, title, owner?, target?, from?}`: `owner` is an opaque handle. `target` (of `targets {repo}`) defaults to the default branch; on any other one landings stay local: no push, `after_land` or fix task. `from` goes on with an ended workspace: a released one on its branch, a landed one afresh from `target`, both also under `worktree: false`
- **`sync`**: the host's call at a turn boundary, by the rules [above](#keeping-up-to-date). A changed lockfile reinstalls the packages
- **`review`** `{id, brief?}`: detached; judges the diff against `base`, not the UI; `brief` is the user's intent, never proof. An approval holds until the worktree or the target changes: until then no new review starts, whatever the `brief`
- **`land`**: detached
  1. `gates` run on the worktree for what they repair; their verdict blocks nothing
  2. The commit message: the stored one, committed as it is, else asked of the thread that did the work, however long it was idle. Without a valid answer the landing is refused before anything is committed: store the message, then land again
     - A landing on the default branch also gets a changelog entry. One missing beside a stored message is asked for alone, with `changelog: true` and only while the thread's context is cached; else the message's body stands in
  3. One gated commit moves the target, at most once also after a crash. `skipGates` lands without gates and without a turn in the merge queue
  4. On the default branch push and `after_land`; then the release. The push first passes the gates of every earlier landing in it whose push was refused by its checks, also with `skipGates`; a change's remembered gates with a command `factory.yaml` no longer names are replaced by the current ones
  5. `merge_gates` run on the landed commit (`fullRun`). A failure never undoes the landing: on the default branch it starts a fix task, or names the unfinished one
- **A refused landing** (`lastLand.reason`) keeps work and message. Uncommitted `protected` paths refuse it; edits made while it lands stay on the branch
- **`lastLand.detail` of a landing that succeeded** names what still needs a look: a branch that stays because it holds such edits, a refused push, a failed sync of what builds on the target, an `after_land` hook that did not start. The landing stands all the same
- **`land` and `release` answer `busy`** and change nothing while a session's turn runs in the worktree, the caller's own included. From `landing` until the folder is freed the Pi extension ends every run that starts there; after a failed landing turns begin again
- **`commitMessage`** `{id, message}`: the landing's message, committed as is; the workspace's agent stores it once its work is ready and anew when the work changes. Its title may have any form, as the target may follow other conventions; a factory ID or an exceeded limit is refused ([commit messages](../README.md#commit-messages)). Refused while landing and once ended
- **`rename`**: `git branch -m`
- **`release`**: commits open work, frees the slot; the branch stays until the target has its commits
- **`actions`** of its view: what its state accepts now, by the one check every step throws (`workspaceRefusal` in `src/workspace/workspaces.ts`)
- Only a landing or `release` ends it, never its age
- `tasks.wait {workspaces}` waits for a land or review; it, `get` and `list` resume an interrupted one
- Board: `workspaces` of `waves.list` ([`VIEWS.md`](../VIEWS.md))
