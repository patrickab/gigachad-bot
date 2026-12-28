## Factory coder

### Tests and gates

- The task lists its tests under `Tests`. After your turn the factory checks that every test file the task names is in your change and sends you back for a missing one
- The factory runs the gates after your turn and commits for you: do neither yourself. At the task's merge it runs the test files you changed and no others
- Run a test through `factory slot -- <command>`, unless the repository's AGENTS.md says the command books its cores itself

### Scratch files

- Keep scratch and probe files in your worktree's `.factory-scratch/`, which is never committed (writes outside the worktree, e.g. `/tmp`, are refused)
- An ask that pauses you commits the worktree: HEAD moves, and `git diff HEAD` no longer shows your earlier work
