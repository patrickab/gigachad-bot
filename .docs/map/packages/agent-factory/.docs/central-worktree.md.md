# `packages/agent-factory/.docs/central-worktree.md`

Explains where factory work collects before it lands: central branches, their worktrees, syncs, landings and workspaces.

For whoever changes how the factory's branches follow each other or what a landing puts on a target, or runs an agent host that keeps workspaces (a chat's own branch and folder). It shows with a diagram how task worktrees, waves, plans and workspaces build on a target branch, and what comes back down when that branch moves. The sync and conflict rules of plans and waves stand in the planning document beside it.

Consumes:
- The fields and values of `CentralRules` in src/central-worktree/central.ts: a changed one makes the table of differences wrong
- The commits and replace refs of src/task/landing-commit.ts and src/plan/plan-landing.ts and the record of src/base/landed-commits.ts, which the section on landings describes
- The states and accepted actions of a workspace in src/workspace/workspaces.ts, which its state diagram shows

Provides:
- The list of rules in which plans, waves and workspaces differ, each with its reason or the statement that none is recorded
- What each kind of landing leaves on a target (goal commits, merge commit, replace ref under `refs/factory/landed/`) and how to merge such a target by hand
- How a lone task and a workspace take in what lands on their target, and the entry points of the shared sync run
- The rules of workspaces for an agent host: open, sync, review, landing and release

Facts:
- The replace refs are never pushed: another clone or host sees the clean history alone
- Merging a landed target by hand into a branch with the original commits needs `GIT_REPLACE_REF_BASE=refs/factory/landed/`, else git can report conflicts on landed goals
- Landing or releasing a workspace answers `busy` and changes nothing while a session with the factory's Pi extension has a turn running in its worktree, the caller's own included; a turn of any other agent goes unnoticed
- Uncommitted changes to `protected` paths refuse a workspace's landing; edits made while it lands stay on its branch, which `lastLand.detail` tells
- A workspace or wave that lands on a branch other than the default one stays local: no push and no `after_land` hook, for a workspace also no fix task
- The state diagram leaves out that a review or refused landing ends in `conflict` while a conflict is unresolved; the text below it says so

## Directory

- [`packages/agent-factory/.docs/`](../.docs.md)
