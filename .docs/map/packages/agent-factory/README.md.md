# `packages/agent-factory/README.md`

Explains what the agent factory is: architecture in one picture, features, terms, settings, installation, stored state.

The starting point for anyone new to the factory, which runs coding agents in their own git worktrees, checks their work and lands it. It opens with a diagram of who works for and writes to whom and how finished tasks become a merged wave, and a table that leads to the document of each large feature, then defines the terms the code assumes. It also documents what a repository has to declare to be worked on, what a machine needs, how agents running as engine threads differ from a terminal Pi, how heavy commands share the machine's cores, and how other hosts supervise the factory.

Consumes:
- The default cap of reading folders, which src/pool owns: a changed default there makes the concepts table wrong
- The path and entry names of the machine file, which packages/machine-settings owns; its README holds the entries' meaning and defaults
- The uses, browser figures, waiting order, overtaking limits and granting of the core budget in src/pool: a change there makes the section on it wrong
- The promotion and rollback rules of src/release.ts: the way back to an earlier release depends on them

Provides:
- Where goals, contracts, task requests and handoff notes lie, through which the factory's agents hand work over
- The table of the factory's large features with the document of each
- The key reference of `factory.yaml`, a repository's contract with the factory, and which processes tolerate keys they do not know
- Which entries of the machine file size the core budget and the pi-slots, when a change of it acts, the order in which commands wait, who grants them cores and how browsers count
- Which release (the factory's code as one landed commit) a chat, a wave, a task and a new start run on, and when a release is deleted
- Which agents work in a prepared folder and which in a bare one, what sets the cap of each kind, and how a reading agent runs a test
- The main locations of persistent state: factory home, map store, git directory and worktrees, among them workspace review logs and the refs that keep reviewed trees
- The install steps and the external programs that must be on PATH
- Which Pi engine service agents use with and without the `engine` key
- How an agent thread differs from the owner's own Pi, and how to get back to a release with Pi processes
- The protocol by which a chat thread of another app becomes a supervisor: issue, bind and revoke a grant
- How notices reach such a supervisor thread: whole for the agent, one short line in the transcript, and when they start a turn
- How notices reach an engine session without a binding once its own Pi process is gone
- The stages of a task
- How a program reads the figures of finished waves and workspace reviews as rows (`figures.export`), what those rows may hold, and what reviews found and read (`reviews.findings`, `reviews.texts`)

Facts:
- Every agent of the factory is a Pi engine thread and fails when the engine cannot be reached; without the `engine` key only an already running service is used
- `rollback` only swaps current and previous, and `promote` never moves to an ancestor, so the lasting way back is a revert landed on master
- An invalid machine file fails every booking of cores and every use of a pi-slot, so a gate run ends in an error and gives no verdict
- A waiting command of an older release takes no grants from others and starts itself by its own rule, so newer waiters may pass it, also past the overtaking limit
- A gate exit code of 75 means a broken environment; any other non-zero code is a failure, and a failed step is rerun once, unless it was killed, timed out or reports that it reran its tests itself
- `factory.yaml` is read from a commit of the target branch for a task's, a workspace's and a wave's gates, but from its own branch's tip for a plan's landing and a wave's review preview; its `settings` and `categories_findings` from the tip of the default branch
- Unknown keys in `factory.yaml` are refused by name, except by the runners of a wave and of its tasks while their release is not `current`: they set them aside, run nothing those keys ask for and tell the supervisor
- A chat keeps the release it loaded until `/reload`, while the waves and tasks it starts are prepared in the release their runner runs on
- A start whose release cannot run it fails and names that release; there is no fallback to another one
- A task outside a wave merges without a review, once its agent ended and its gates passed
- A restart of the tool server loses supervisor grants that were not bound yet: they have to be issued anew

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
