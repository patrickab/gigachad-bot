# `packages/agent-factory/README.md`

Explains what the agent factory is: its concepts, lifecycles, repository settings, installation and stored state.

The starting point for anyone new to the factory, which runs coding agents in their own git worktrees, checks their work and lands it. It defines the terms the code assumes (task, round, wave, plan, contract, release, workspace, central branch, the folders agents work in) and says who decides what. It also documents what a repository has to declare to be worked on, what a machine needs, how agents running as engine threads differ from a terminal Pi, how heavy commands share the machine's cores, and how other hosts supervise the factory or keep workspaces in it.

Consumes:
- The default cap of reading folders, which src/pool owns: a changed default there makes the concepts table wrong
- The path and entry names of the machine file, which packages/machine-settings owns; its README holds the entries' meaning and defaults
- The uses, browser figures, waiting order, overtaking limits and granting of the core budget in src/pool: a change there makes the section on it wrong
- The fields and values of `CentralRules` in src/central/central.ts: a changed one makes the table of differences wrong
- The promotion and rollback rules of src/release.ts: the way back to an earlier release depends on them

Provides:
- The key reference of `factory.yaml`, a repository's contract with the factory
- Which entries of the machine file size the core budget and the pi-slots, when a change of it acts, the order in which commands wait, who grants them cores and how browsers count
- The stages of a task, a wave and a plan, with the reasons a wave can be blocked
- The states of a plan that waits for other plans, when it starts by itself, and what happens behind a cancelled or failed plan
- Which release (the factory's code as one landed commit) a chat, a wave, a task and a new start run on, and when a release is deleted
- Which agents work in a prepared folder and which in a bare one, what sets the cap of each kind, and how a reading agent runs a test
- How a commit on a target branch reaches the central branches and task worktrees below it
- The rules of workspaces, the central worktrees that agents outside the factory edit: sync, review, landing and release
- The main locations of persistent state: factory home, map store, git directory and worktrees
- The install steps and the external programs that must be on PATH
- Which Pi engine service agents use with and without the `engine` key
- How an agent thread differs from the owner's own Pi, and how to get back to a release with Pi processes
- The protocol by which a chat thread of another app becomes a supervisor: issue, bind and revoke a grant
- How notices reach such a supervisor thread: whole for the agent, one short line in the transcript, and when they start a turn
- How notices reach an engine session without a binding once its own Pi process is gone
- The list of rules in which plans, waves and workspaces differ, each with its reason or the statement that none is recorded

Facts:
- Every agent of the factory is a Pi engine thread and fails when the engine cannot be reached; without the `engine` key only an already running service is used
- `rollback` only swaps current and previous, and `promote` never moves to an ancestor, so the lasting way back is a revert landed on master
- Landing or releasing a workspace answers `busy` and changes nothing while a session with the factory's Pi extension has a turn running in its worktree, the caller's own included; a turn of any other agent goes unnoticed
- Uncommitted changes to `protected` paths refuse a workspace's landing; edits made while it lands stay on its branch, which `lastLand.detail` tells
- A sync run reaches plans, waves and workspaces alike, also those below a plan's central branch; only the tip of the branch it starts at needs a green gate
- A plan, wave or workspace whose sync fails is logged and holds back no other branch
- Approving a plan starts it at once without open links, else when the last linked plan lands, unless the start is refused, for example for an open question; once started, its links and approval cannot be edited
- An invalid machine file fails every booking of cores and every use of a pi-slot, so a gate run ends in an error and gives no verdict
- A waiting command of an older release takes no grants from others and starts itself by its own rule, so newer waiters may pass it, also past the overtaking limit
- A gate exit code of 75 means a broken environment; any other non-zero code is a failure, and a failed step is rerun once, unless it was killed, timed out or reports that it reran its tests itself
- `factory.yaml` is read from a commit of the target branch for a task's, a workspace's and a wave's gates, but from its own branch's tip for a plan's landing and a wave's review preview; its `settings` and `categories_findings` from the tip of the default branch
- Unknown keys in `factory.yaml` are refused by name
- A chat keeps the release it loaded until `/reload`, while the waves and tasks it starts are prepared in the release their runner runs on
- A start whose release cannot run it fails and names that release; there is no fallback to another one
- A task outside a wave merges without a review, once its agent ended and its gates passed
- The factory brings a wave task's worktree up to date from the wave's central branch, not from the target branch; a task outside a wave gets the target branch itself
- A workspace or wave that lands on a branch other than the default one stays local: no push and no `after_land` hook, for a workspace also no fix task
- A restart of the tool server loses supervisor grants that were not bound yet: they have to be issued anew
- Uncommitted files in the target's checkout that collide with a landing make a plan's landing wait; a workspace's landing is refused for them

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
